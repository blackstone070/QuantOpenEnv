import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { call, type Info, type RecentRun, type Stock } from './api';
import { PlayView } from './PlayView';
import { RunView } from './RunView';
import { StockPicker } from './StockPicker';
import { Compare, Leaderboard } from './Tables';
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

function App() {
  const hash = useRoute();
  const [info, setInfo] = useState<Info | null>(null);
  const [recent, setRecent] = useState<RecentRun[]>([]);
  const [stock, setStock] = useState<Stock | null>(null);
  const [agent, setAgent] = useState('ppo');
  const [period, setPeriod] = useState('any');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [game, setGame] = useState(0);
  const runId = hash.match(/^#\/run\/(\w+)/)?.[1];
  const playing = hash.startsWith('#/play');

  useEffect(() => {
    call<Info>('info').then(setInfo).catch(e => setError(e.message));
    call<Stock>('stocks/SPY').then(first => setStock(now => now ?? first)).catch(e => setError(e.message));
  }, []);
  useEffect(() => { call<RecentRun[]>('runs').then(setRecent).catch(() => {}); }, [hash]);

  function pick(next: Stock) {
    setStock(next); setError('');
    if (!next.periods.includes(period)) setPeriod('any');
    if (playing) setGame(n => n + 1);
  }

  async function start() {
    setBusy(true); setError('');
    try { location.hash = `#/run/${(await call<{ id: string }>('runs', { agent, symbol: stock!.symbol, period })).id}`; } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  const shown = runId ?? (playing ? undefined : recent[0]?.id);
  return (
    <>
      <header className="wrap"><a className="brand" href="#/">QuantOpenEnv</a><nav><a href="/docs">API</a><a href={REPO}>GitHub</a></nav></header>
      <main className="wrap">
        <h1>Test trading agents on any stock.</h1>
        <p className="lead">Pick a stock from Yahoo Finance. Agents trade 60 real days of it without knowing the name or the dates. Then open any day to read what the agent saw and why it traded.</p>
        {info && (
          <form className="controls" onSubmit={e => { e.preventDefault(); start(); }}>
            <StockPicker info={info} stock={stock} onStock={pick} />
            <label>Agent<select value={agent} onChange={e => setAgent(e.target.value)}>{info.agents.map(a => <option key={a.name} value={a.name} disabled={!a.ready}>{a.label}{a.ready ? '' : ', needs an API key'}</option>)}</select></label>
            <label>Period<select value={period} onChange={e => setPeriod(e.target.value)}>{info.periods.map(p => <option key={p.name} value={p.name} disabled={!!stock && !stock.periods.includes(p.name)}>{p.label}</option>)}</select></label>
            <div className="buttons">
              <button className="main" disabled={busy || !stock}>{busy ? 'Running' : 'Run agent'}</button>
              <a className="plain" href="#/play" onClick={() => setGame(n => n + 1)}>{playing ? 'Start over' : 'Trade it yourself'}</a>
            </div>
          </form>
        )}
        {error && <p className="bad" role="alert">{error}</p>}
        {info && stock && playing && <PlayView key={game} stock={stock} period={period} />}
        {info && shown && <RunView key={shown} id={shown} info={info} />}
        {stock && <Compare stock={stock} />}
        {info && <Leaderboard info={info} />}
        {info && recent.length > 0 && (
          <section><h2>Recent runs</h2>
            <ul className="recent">{recent.map(r => <li key={r.id}><a href={`#/run/${r.id}`}>{r.label} on {r.symbol}</a><span>{info.periods.find(p => p.name === r.period)?.label}</span><b>{r.score.toFixed(2)}</b></li>)}</ul></section>
        )}
        <section className="connect"><h2>Connect your own agent</h2>
          <p>Any AI assistant that supports MCP can search stocks and trade here. Add this address as an MCP server, then ask it to start an episode:</p>
          <code>{location.origin}/tools/mcp</code>
          <p>Training code can use the OpenEnv client or the Gymnasium environment. Both are explained <a href={REPO}>on GitHub</a>.</p></section>
      </main>
      <footer className="wrap"><span>Made by <a href="https://blackstone070.github.io/">Devesh Joshi</a></span><span>Prices from Yahoo Finance. A simulation on past prices, not investment advice.</span></footer>
    </>
  );
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
