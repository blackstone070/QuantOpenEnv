import { useEffect, useMemo, useState } from 'react';
import { call, day as date, money, percent, type Info, type Run, type Seen, type Span } from './api';
import { Chart } from './Chart';

const SEEN: [string, string, (n: number) => string][] = [
  ['price', 'Price, rescaled', n => n.toFixed(2)], ['return_5d', 'Last 5 days', n => percent(n)], ['return_20d', 'Last 20 days', n => percent(n)],
  ['volatility', 'Volatility now', n => `${(n * 100).toFixed(0)}%`], ['usual_volatility', 'Usual volatility', n => `${(n * 100).toFixed(0)}%`], ['rsi', 'RSI', n => n.toFixed(0)],
  ['vs_sma200', 'Against 200-day average', n => percent(n)], ['weight', 'Held in the stock', n => `${(n * 100).toFixed(0)}%`], ['drawdown', 'Below its peak', n => `${(n * 100).toFixed(1)}%`],
];
export const SeenList = ({ seen }: { seen: Seen }) => (
  <dl className="seen">{SEEN.map(([key, name, show]) => <div key={key}><dt>{name}</dt><dd>{show(seen[key])}</dd></div>)}</dl>
);

const time = (us: number) => us < 1000 ? `${us} µs` : us < 1e6 ? `${(us / 1000).toFixed(1)} ms` : `${(us / 1e6).toFixed(1)} s`;

function describe(span: Span, currency: string) {
  const a = span.attributes;
  if (span.name === 'decide') return `${Number(a.target) < 0 ? 'Keep the position.' : `Move to ${(Number(a.target) * 100).toFixed(0)}% in the stock.`} ${a.reason ?? ''}`;
  if (span.name === 'fill') return Number(a.shares) ? `${Number(a.shares) > 0 ? 'Bought' : 'Sold'} ${Math.abs(Number(a.shares)).toFixed(1)} shares at the next open, ${Number(a.price).toFixed(2)}. Cost ${money(Number(a.cost), currency, 2)}.` : 'No trade.';
  if (span.name === 'risk_check') return String(a.result ?? '');
  if (span.name.startsWith('chat')) return `${a['gen_ai.usage.input_tokens'] ?? 0} tokens in, ${a['gen_ai.usage.output_tokens'] ?? 0} out. ${a['gen_ai.output.messages'] ?? 'No answer.'}`;
  return `Reward ${(Number(a.reward) * 100).toFixed(2)}. Portfolio ${money(Number(a.value), currency)} at the close.`;
}

function Trace({ root, spans, currency }: { root: Span; spans: Span[]; currency: string }) {
  const rows: [Span, number][] = [];
  const walk = (span: Span, depth: number) => { rows.push([span, depth]); spans.filter(s => s.parent === span.id).forEach(s => walk(s, depth + 1)); };
  walk(root, 0);
  return (
    <ol className="trace">{rows.map(([span, depth]) => (
      <li key={span.id} style={{ paddingLeft: depth * 18 }}>
        <div className="line"><b>{span.name.replace('_', ' ')}</b><span>{time(span.duration)}</span></div>
        <div className="time"><i style={{ marginLeft: `${Math.min(99, ((span.start - root.start) / Math.max(1, root.duration)) * 100)}%`, width: `${Math.max(0.6, (span.duration / Math.max(1, root.duration)) * 100)}%` }} /></div>
        <p>{describe(span, currency)}</p>
      </li>
    ))}</ol>
  );
}

export function RunView({ id, info }: { id: string; info: Info }) {
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState('');
  const [picked, setPicked] = useState(0);

  useEffect(() => {
    let timer = 0, gone = false;
    setRun(null); setError('');
    const load = () => call<Run>(`runs/${id}`).then(next => {
      if (gone) return;
      setRun(next);
      if (next.status === 'running') timer = window.setTimeout(load, 2000);
      else setPicked(next.spans.find(s => s.name === 'fill' && Number(s.attributes.shares))?.start ? firstTrade(next) : 0);
    }).catch(e => !gone && setError(e.message));
    load();
    return () => { gone = true; clearTimeout(timer); };
  }, [id]);

  const view = useMemo(() => {
    if (!run?.spans) return null;
    const days = run.spans.filter(s => s.name === 'day');
    const fills = run.spans.filter(s => s.name === 'fill');
    return {
      days, values: [10000, ...days.map(s => Number(s.attributes.value))], shares: days.map(s => Number(s.attributes.weight)),
      trades: days.flatMap((d, i) => fills.some(f => f.parent === d.id && Number(f.attributes.shares)) ? [i] : []),
    };
  }, [run]);

  if (error) return <p className="bad" role="alert">{error}</p>;
  if (!run) return <p className="note">Loading the run</p>;
  const show = (n: number) => money(n, run.currency);
  const period = info.periods.find(p => p.name === run.period)?.label;
  if (!view) return <p className="note" role="status">{run.label} is trading. Day {run.day} of 60.</p>;
  if (!view.days.length) return <p className="bad">This run stopped before its first day.</p>;
  const current = view.days[Math.min(picked, view.days.length - 1)];
  const at = Math.min(picked, view.days.length - 1);

  return (
    <article>
      <h2>{run.label} on {run.name}</h2>
      <p className="note">{run.symbol}, {date(run.dates[0])} to {date(run.dates[run.dates.length - 1])} ({period}). The agent was not told the stock or the dates.</p>
      {run.status !== 'done' && <p className="bad">This run {run.status === 'failed' ? 'failed' : 'stopped'} on day {view.days.length}, so it has no score.</p>}
      {run.result && (
        <dl className="figures">
          <div><dt>Score, 0.5 is par</dt><dd>{run.result.score.toFixed(2)}</dd></div>
          <div><dt>Return, {percent(run.result.hold_return)} if held</dt><dd>{percent(run.result.return)}</dd></div>
          <div><dt>Worst drop from a peak</dt><dd>{(run.result.max_drawdown * 100).toFixed(1)}%</dd></div>
          <div><dt>Sharpe ratio, {run.result.trades} {run.result.trades === 1 ? 'trade' : 'trades'}</dt><dd>{run.result.sharpe?.toFixed(1) ?? 'None'}</dd></div>
        </dl>
      )}
      <ul className="legend">
        <li><i style={{ background: 'var(--green)' }} />{run.label} {show(view.values[view.values.length - 1])}</li>
        <li><i style={{ background: 'var(--blue)' }} />Buy and hold {show(run.buy_and_hold[run.buy_and_hold.length - 1])}</li>
        <li><i style={{ background: 'var(--muted)' }} />Half cash, half stock {show(run.half[run.half.length - 1])}</li>
        <li><i className="dot" />Trade</li>
      </ul>
      <Chart label={`Portfolio value of ${run.label} over ${view.days.length} days`} days={view.days.length} format={show} marks={view.trades} shares={view.shares} picked={at} onPick={setPicked}
        lines={[{ name: 'agent', color: 'var(--green)', values: view.values }, { name: 'hold', color: 'var(--blue)', values: run.buy_and_hold }, { name: 'half', color: 'var(--muted)', values: run.half, dashed: true }]} />
      <div className="scrub">
        <label htmlFor="day">Day {at}, {date(run.dates[at])}</label>
        <input id="day" type="range" min="0" max={view.days.length - 1} value={at} onChange={e => setPicked(+e.target.value)} />
        <button className="plain" disabled={!view.trades.some(d => d > at)} onClick={() => setPicked(view.trades.find(d => d > at)!)}>Next trade</button>
      </div>
      <div className="inspect">
        <section><h3>What the agent saw</h3><SeenList seen={JSON.parse(String(current.attributes.seen))} /></section>
        <section><h3>What it did</h3><Trace root={current} spans={run.spans} currency={run.currency} /></section>
      </div>
    </article>
  );
}

function firstTrade(run: Run) {
  const days = run.spans.filter(s => s.name === 'day');
  const first = run.spans.find(s => s.name === 'fill' && Number(s.attributes.shares));
  return Math.max(0, days.findIndex(d => d.id === first?.parent));
}
