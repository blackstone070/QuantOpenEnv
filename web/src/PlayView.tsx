import { useEffect, useRef, useState } from 'react';
import { call, money, type Play, type Stock } from './api';
import { Chart } from './Chart';
import { SeenList } from './RunView';

/** A person trades the same hidden days the agents get. */
export function PlayView({ stock, period }: { stock: Stock; period: string }) {
  const [game, setGame] = useState<Play | null>(null);
  const [prices, setPrices] = useState<number[]>([]);
  const [target, setTarget] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    call<Play>('play', { symbol: stock.symbol, period }).then(next => { setGame(next); setPrices([next.seen.price]); }).catch(e => setError(e.message));
  }, []);

  async function move(days: number) {
    setBusy(true); setError('');
    try {
      let next = game!;
      for (let i = 0; i < days && !next.done; i++) {
        next = await call<Play>(`play/${next.run_id}`, { target: i === 0 && Math.abs(target - next.seen.weight) > 0.03 ? target : null });
        setPrices(old => [...old, next.seen.price]);
        setGame(next);
      }
      if (next.done) location.hash = `#/run/${next.run_id}`;
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  if (!game) return error ? <p className="bad" role="alert">{error}</p> : <p className="note">Picking 60 days</p>;
  return (
    <article>
      <h2>Your turn to trade {stock.name}</h2>
      <p className="note">You have {money(game.seen.value, stock.currency)} and {game.seen.days_left} days left. The dates are shown at the end. Each trade costs 0.1%.</p>
      <Chart label="Rescaled price so far" days={60} format={n => n.toFixed(1)} lines={[{ name: 'price', color: 'var(--blue)', values: prices }]} />
      <div className="order">
        <fieldset><legend>Share to hold in the stock</legend>
          {[0, 0.25, 0.5, 0.75, 1].map(share => <label key={share}><input type="radio" name="share" checked={target === share} onChange={() => setTarget(share)} /><span>{share * 100}%</span></label>)}
        </fieldset>
        <button className="main" disabled={busy} onClick={() => move(1)}>Next day</button>
        <button className="plain" disabled={busy} onClick={() => move(5)}>Next 5 days</button>
      </div>
      {error && <p className="bad" role="alert">{error}</p>}
      <SeenList seen={game.seen} />
    </article>
  );
}
