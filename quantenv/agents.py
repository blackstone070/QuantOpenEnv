"""Trading agents. Each one reads an observation and returns the share to hold in the stock (None to keep it) with a reason."""
import json
from pathlib import Path

import numpy as np

POLICY = Path(__file__).parent.parent / "data" / "ppo_policy.json"
TARGETS = (0.0, 0.5, 1.0)


class Cash:
    name, label = "cash", "Stay in cash"

    def decide(self, seen: dict) -> tuple[float | None, str]:
        return None, "Never trades."


class BuyAndHold:
    name, label = "buy_and_hold", "Buy and hold"

    def decide(self, seen):
        return (1.0, "Buys once on the first day.") if seen["day"] == 0 else (None, "Keeps holding.")


class RsiMacd:
    """The signal rules from the first version of this project."""
    name, label = "rsi_macd", "RSI and MACD rules"

    def decide(self, seen):
        rsi, rising = seen["rsi"], seen["macd"] > seen["macd_signal"]
        if rsi < 35 or (rising and rsi < 65):
            return 1.0, f"RSI {rsi:.0f} and MACD {'above' if rising else 'below'} its signal line: buy."
        if rsi > 70 or not rising:
            return 0.0, f"RSI {rsi:.0f} and MACD {'above' if rising else 'below'} its signal line: sell."
        return None, f"RSI {rsi:.0f} gives no clear signal."


class Trend:
    """Holds the stock above its 200-day average, and less of it when it moves more than usual."""
    name, label = "trend", "Trend with volatility limit"

    def decide(self, seen):
        if seen["vs_sma200"] < 0:
            return 0.0, f"Price is {-seen['vs_sma200']:.1%} below its 200-day average: stay out."
        target = round(min(1.0, seen["usual_volatility"] / max(seen["volatility"], 0.01)), 1)
        if abs(target - seen["weight"]) < 0.15:
            return None, f"Uptrend, and the position still fits volatility of {seen['volatility']:.0%}."
        return target, f"Uptrend with volatility of {seen['volatility']:.0%}: hold {target:.0%}."


def features(seen: dict) -> np.ndarray:
    """Observation as small numbers for the neural network, measured against how far the stock usually moves."""
    daily = max(seen["usual_volatility"], 0.02) / 252**0.5
    return np.clip(np.array([
        seen["return_1d"] / daily / 2, seen["return_5d"] / daily / 4.5, seen["return_20d"] / daily / 9, seen["return_60d"] / daily / 15,
        np.log(max(seen["volatility"], 0.01) / max(seen["usual_volatility"], 0.02)) * 1.5, (seen["rsi"] - 50) / 25,
        seen["macd"] / daily / 2, (seen["macd"] - seen["macd_signal"]) / daily,
        seen["vs_sma50"] / daily / 8, seen["vs_sma200"] / daily / 16,
        seen["weight"] * 2 - 1, seen["drawdown"] / daily / 8, seen["days_left"] / 30 - 1,
    ]), -3, 3)


class PPO:
    """Neural network trained with PPO on many stocks from 2009 to 2016. Trained in PyTorch, served with NumPy to fit a small server."""
    name, label = "ppo", "PPO neural network"

    def __init__(self, layers=None):
        layers = layers or json.loads(POLICY.read_text())["layers"]
        self.layers = [(np.array(layer["w"]), np.array(layer["b"])) for layer in layers]

    def decide(self, seen):
        x = features(seen)
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        logits = w @ x + b
        chances = np.exp(logits - logits.max())
        chances /= chances.sum()
        best = int(chances.argmax())
        return TARGETS[best], "The network's preference: none {:.0%}, half {:.0%}, all {:.0%}.".format(*chances)


AGENTS = {agent.name: agent for agent in (BuyAndHold, Cash, RsiMacd, Trend, PPO)}
