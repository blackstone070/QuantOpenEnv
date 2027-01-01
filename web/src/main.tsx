import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { call, percent, type Info, type RecentRun } from './api';
import { PlayView } from './PlayView';
import { RunView } from './RunView';
import './style.css';

const REPO = 'https://github.com/blackstone070/QuantOpenEnv';

function useRoute() {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const update = () => setHash(location.hash);
    addEventListener('hashchange', update);
    return () => removeEventListener('hashchange', update);
  }, []);
  return hash;
}

function Leaderboard({ info }: { info: Info }) {
  return (
    <section>
      <h2>Leaderboard</h2>
      <p className="note">Average score over {info.benchmark.seeds} random 60-day periods in each market. The neural network trained on 2009 to 2016 only, so it had seen none of these.</p>
      <div className="scroll"><table>
        <thead><tr><th>Agent</th><th>Average</th>{info.tasks.map(t => <th key={t.name}>{t.label}</th>)}</tr></thead>
        <tbody>{info.benchmark.agents.map(row => (
          <tr key={row.agent}><th scope="row">{row.label}</th><td><b>{row.score.toFixed(2)}</b></td>
            {info.tasks.map(t => <td key={t.name}><b className={row.tasks[t.name].score >= 0.5 ? 'up' : 'down'}>{row.tasks[t.name].score.toFixed(2)}</b><small>{percent(row.tasks[t.name].return)}</small></td>)}</tr>
        ))}</tbody>
      </table></div>
      <p className="note">A score of 0.5 equals keeping half in cash and half in SPY. Return adds to the score and half of the worst drop from a peak takes away. The small figure is the average return. Many periods overlap, so small gaps between agents mean little.</p>
    </section>
  );
}

function App() {
  const hash = useRoute();
  const [info, setInfo] = useState<Info | null>(null);
  const [recent, setRecent] = useState<RecentRun[]>([]);
  const [agent, setAgent] = useState('ppo');
  const [task, setTask] = useState('crash_2020');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const runId = hash.match(/^#\/run\/(\w+)/)?.[1];
  const playing = hash.startsWith('#/play');

  useEffect(() => { call<Info>('info').then(setInfo).catch(e => setError(e.message)); }, []);
  useEffect(() => { call<RecentRun[]>('runs').then(setRecent).catch(() => {}); }, [hash]);

  async function start() {
    setBusy(true); setError('');
    try { location.hash = `#/run/${(await call<{ id: string }>('runs', { agent, task })).id}`; } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  const shown = runId ?? (playing ? undefined : recent[0]?.id);
  return (
    <>
      <header className="wrap"><a className="brand" href="#/">QuantOpenEnv</a><nav><a href="/docs">API</a><a href={REPO}>GitHub</a></nav></header>
      <main className="wrap">
        <h1>Watch a trading agent make every decision.</h1>
        <p className="lead">Agents get 60 days of real SPY prices with the dates hidden. See how each one scores, then open any day to read what it saw and why it traded.</p>
        <form className="controls" onSubmit={e => { e.preventDefault(); start(); }}>
          <label>Agent<select value={agent} onChange={e => setAgent(e.target.value)}>{info?.agents.map(a => <option key={a.name} value={a.name} disabled={!a.ready}>{a.label}{a.ready ? '' : ', needs an API key'}</option>)}</select></label>
          <label>Market<select value={task} onChange={e => setTask(e.target.value)}>{info?.tasks.map(t => <option key={t.name} value={t.name}>{t.label}</option>)}</select></label>
          <button className="main" disabled={busy || !info}>{busy ? 'Running' : 'Run agent'}</button>
          <a className="plain" href="#/play" onClick={e => { if (playing) { e.preventDefault(); location.reload(); } }}>{playing ? 'Start over' : 'Trade it yourself'}</a>
        </form>
        {error && <p className="bad" role="alert">{error}</p>}
        {info && playing && <PlayView />}
        {info && shown && <RunView key={shown} id={shown} info={info} />}
        {info && <Leaderboard info={info} />}
        {info && recent.length > 0 && (
          <section><h2>Recent runs</h2>
            <ul className="recent">{recent.map(r => <li key={r.id}><a href={`#/run/${r.id}`}>{r.label}</a><span>{info.tasks.find(t => t.name === r.task)?.label}</span><b>{r.score.toFixed(2)}</b></li>)}</ul></section>
        )}
        <section className="connect"><h2>Connect your own agent</h2>
          <p>Any AI assistant that supports MCP can trade here. Add this address as an MCP server, then ask it to start an episode:</p>
          <code>{location.origin}/tools/mcp</code>
          <p>Training code can use the OpenEnv client or the Gymnasium environment. Both are explained <a href={REPO}>on GitHub</a>.</p></section>
      </main>
      <footer className="wrap"><span>Made by <a href="https://blackstone070.github.io/">Devesh Joshi</a></span><span>A simulation on past prices, not investment advice.</span></footer>
    </>
  );
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
