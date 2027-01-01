"""Train the PPO agent on many stocks: python -m quantenv.train prices-folder

Learns on 2009 to 2016 and picks the best checkpoint on 2018 to 2019. The benchmark's stocks and years are never used here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .agents import POLICY, PPO
from .env import DAYS, Episode
from .gym_env import TradingEnv
from .snapshot import read
from .universe import TRAINING

ENVS, GAMMA, LAMBDA, CLIP = 64, 0.997, 0.95, 0.2


def network(outputs):
    return nn.Sequential(nn.Linear(13, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, outputs))


def validate(policy, stocks) -> float:
    """Average reward over every stretch of 2018 and 2019, on the scale of the score."""
    agent, rewards = PPO(export(policy)), []
    for prices in stocks:
        first, last = prices.between("2018-01-01", "2019-12-31")
        for start in range(first, last - DAYS + 1, DAYS):
            episode = Episode(prices, start=start)
            while not episode.done:
                episode.step(agent.decide(episode.observe())[0])
            rewards.append(episode.total_reward / episode.usual_move)
    return float(np.mean(rewards))


def export(policy) -> list[dict]:
    return [{"w": [[round(x, 3) for x in row] for row in m.weight.tolist()], "b": [round(x, 3) for x in m.bias.tolist()]}
            for m in policy if isinstance(m, nn.Linear)]


def train(stocks, seed: int, updates: int):
    torch.manual_seed(seed)
    policy, critic = network(3), network(1)
    nn.init.zeros_(policy[-1].weight)
    optimiser = torch.optim.Adam([*policy.parameters(), *critic.parameters()], lr=1e-3, eps=1e-5)
    envs = [TradingEnv(stocks) for _ in range(ENVS)]
    best, best_layers = -np.inf, None

    for update in range(updates):
        optimiser.param_groups[0]["lr"] = 1e-3 * (1 - update / updates)
        # Every episode lasts the same 60 days, so one rollout is one full episode in each copy
        seen = torch.tensor(np.stack([env.reset(seed=seed * 1_000_000 + update * ENVS + i)[0] for i, env in enumerate(envs)]))
        log = {"seen": [], "action": [], "logp": [], "reward": [], "value": []}
        with torch.no_grad():
            for _ in range(DAYS):
                choice = Categorical(logits=policy(seen))
                action = choice.sample()
                steps = [env.step(a) for env, a in zip(envs, action)]
                for key, value in zip(log, (seen, action, choice.log_prob(action), torch.tensor([s[1] for s in steps], dtype=torch.float32) * 10, critic(seen)[:, 0])):
                    log[key].append(value)
                seen = torch.tensor(np.stack([s[0] for s in steps]))
        log = {key: torch.stack(value) for key, value in log.items()}
        advantage, running = torch.zeros(DAYS, ENVS), torch.zeros(ENVS)
        for t in reversed(range(DAYS)):
            following = log["value"][t + 1] if t + 1 < DAYS else 0.0
            running = log["reward"][t] + GAMMA * following - log["value"][t] + GAMMA * LAMBDA * running
            advantage[t] = running
        returns = (advantage + log["value"]).flatten()
        flat = {key: value.flatten(0, 1) for key, value in log.items()}
        advantage = advantage.flatten()

        for _ in range(4):
            for batch in torch.randperm(DAYS * ENVS).split(960):
                choice = Categorical(logits=policy(flat["seen"][batch]))
                a = advantage[batch]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (choice.log_prob(flat["action"][batch]) - flat["logp"][batch]).exp()
                loss = (-torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                        + 0.5 * (critic(flat["seen"][batch])[:, 0] - returns[batch]).pow(2).mean() - 0.005 * choice.entropy().mean())
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 0.5)
                optimiser.step()

        if update % 10 == 9:
            score = validate(policy, stocks)
            if score > best:
                best, best_layers = score, export(policy)
            print(f"seed {seed} update {update + 1}: train {flat['reward'].sum() / ENVS / 10:+.4f}, validation {score:+.4f}", flush=True)
    return best, best_layers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--updates", type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stocks = read(args.folder, TRAINING)
    print(f"Training on {len(stocks)} stocks.")
    runs = [(*train(stocks, seed, args.updates), seed) for seed in range(args.first_seed, args.first_seed + args.seeds)]
    score, layers, seed = max(runs, key=lambda run: run[0])
    POLICY.write_text(json.dumps({"stocks": [s.symbol for s in stocks], "trained_on": "2009 to 2016", "chosen_on": "2018 to 2019", "seed": seed, "validation_reward": round(score, 5), "layers": layers}))
    print(f"Saved seed {seed} with validation reward {score:+.4f}")
