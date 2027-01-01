import { useEffect, useState } from 'react';
import { call, percent, type Comparison, type Info, type Stock, type Summary } from './api';

/** Where the score lies between 0.2 and 0.8. The band is the range the true average is likely to be in. */
const place = (score: number) => Math.max(0, Math.min(100, (score - 0.2) / 0.6 * 100));
const Range = ({ row }: { row: Summary }) => (
  <div className="range" role="img" aria-label={`Score ${row.score.toFixed(2)}, likely between ${row.low.toFixed(2)} and ${row.high.toFixed(2)}`}>
    <i style={{ left: `${place(row.low)}%`, width: `${place(row.high) - place(row.low)}%` }} /><b style={{ left: `${place(row.score)}%` }} />
  </div>
);

export function Compare({ stock }: { stock: Stock }) {
  const [data, setData] = useState<Comparison | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let gone = false;
    setData(null); setError('');
    call<Comparison>(`stocks/${encodeURIComponent(stock.symbol)}/compare`).then(next => !gone && setData(next)).catch(e => !gone && setError(e.message));
    return () => { gone = true; };
  }, [stock.symbol]);

  return (
    <section>
      <h2>Which agent is best on {stock.name}?</h2>
      {error && <p className="bad" role="alert">{error}</p>}
      {!data && !error && <p className="note" role="status">Running every agent</p>}
      {data && data.windows === 0 && <p className="note">This stock has no full 60-day stretch outside 2009 to 2019, the years the neural network learned from.</p>}
      {data && data.windows > 0 && (<>
        <p className="note">Every agent traded the same {data.windows} separate 60-day {data.windows === 1 ? 'stretch' : 'stretches'}, outside the years the neural network learned from.{data.windows < 10 && ' That is few, so treat this as a hint only.'}</p>
        <div className="scroll"><table>
          <thead><tr><th>Agent</th><th>Score</th><th className="wide">Likely range, line at 0.5</th><th>Average return</th><th>Beat holding</th><th>Average worst drop</th></tr></thead>
          <tbody>{data.agents.map(row => (
            <tr key={row.agent}><th scope="row">{row.label}</th><td><b>{row.score.toFixed(2)}</b></td><td><Range row={row} /></td>
              <td>{percent(row.return)}</td><td>{row.agent === 'buy_and_hold' ? '' : `${Math.round(row.beat_hold * 100)}% of times`}</td><td>{(row.max_drawdown * 100).toFixed(1)}%</td></tr>
          ))}</tbody>
        </table></div>
        {data.windows > 1 && <p className="note">{verdict(data)}</p>}
      </>)}
    </section>
  );
}

function verdict({ agents }: Comparison) {
  const [first, second] = agents;
  return first.low > second.high ? `${first.label} is clearly ahead here.` : `The ranges of “${first.label}” and “${second.label}” overlap, so there is no clear winner.`;
}

export function Leaderboard({ info }: { info: Info }) {
  const { benchmark } = info, periods = info.periods.filter(p => benchmark.agents[0].periods[p.name]);
  return (
    <section>
      <h2>Leaderboard across stocks</h2>
      <p className="note">Average score on {benchmark.stocks.length} stocks the neural network never trained on, in years it never saw: {benchmark.stocks.join(', ')}.</p>
      <div className="scroll"><table>
        <thead><tr><th>Agent</th><th>Average</th>{periods.map(p => <th key={p.name}>{p.label}</th>)}</tr></thead>
        <tbody>{benchmark.agents.map(row => (
          <tr key={row.agent}><th scope="row">{row.label}</th><td><b>{row.score.toFixed(2)}</b></td>
            {periods.map(p => { const cell = row.periods[p.name]; return <td key={p.name}><b className={cell.score >= 0.5 ? 'up' : 'down'}>{cell.score.toFixed(2)}</b><small>{percent(cell.return)}</small></td>; })}</tr>
        ))}</tbody>
      </table></div>
      <p className="note">A score of 0.5 equals keeping half in cash and half in the stock. Return adds to the score, a fifth of the worst drop takes away, and both are measured against how far the stock usually moves. The small figure is the average return. These companies are all well known today, so holding them looks better than it would for a random stock.</p>
    </section>
  );
}
