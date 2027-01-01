import { useEffect, useRef, useState } from 'react';
import { call, day, money, type Info, type Stock } from './api';

/** Type a name or symbol. Suggestions come from the saved stocks first, then from Yahoo Finance. */
export function StockPicker({ info, stock, onStock }: { info: Info; stock: Stock | null; onStock: (stock: Stock) => void }) {
  const [text, setText] = useState(stock?.symbol ?? '');
  const [found, setFound] = useState<{ symbol: string; name: string }[]>([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [note, setNote] = useState('');
  const [error, setError] = useState('');
  const asked = useRef('');

  useEffect(() => { if (stock) { setText(stock.symbol); setNote(''); } }, [stock]);
  useEffect(() => {
    if (!open) return;
    const words = text.trim().toLowerCase();
    const near = info.stocks.filter(s => s.symbol.toLowerCase().includes(words) || s.name.toLowerCase().includes(words)).slice(0, 8);
    setFound(near); setActive(-1);
    if (words.length < 2 || near.length >= 4) return;
    let gone = false;
    const timer = setTimeout(() => call<{ symbol: string; name: string }[]>(`search?q=${encodeURIComponent(words)}`).then(list => !gone && setFound(list)).catch(() => {}), 350);
    return () => { gone = true; clearTimeout(timer); };
  }, [text, open, info]);

  function choose(symbol: string) {
    symbol = symbol.trim().toUpperCase();
    setOpen(false); setText(symbol); setError('');
    if (!symbol || symbol === stock?.symbol) return setText(stock?.symbol ?? '');
    asked.current = symbol;
    setNote(`Loading ${symbol} from Yahoo Finance`);
    call<Stock>(`stocks/${encodeURIComponent(symbol)}`)
      .then(next => { if (asked.current === symbol) onStock(next); })
      .catch(e => { if (asked.current === symbol) { setNote(''); setError(e.message); } });
  }

  return (
    <div className="picker">
      <label htmlFor="stock">Stock, fund, index or crypto</label>
      <input id="stock" role="combobox" aria-expanded={open} aria-controls="stocks" aria-activedescendant={active >= 0 ? `s${active}` : undefined} autoComplete="off" spellCheck={false}
        placeholder="Apple, TCS.NS, BTC-USD" value={text} onFocus={e => { e.target.select(); }} onClick={() => setOpen(true)}
        onChange={e => { setText(e.target.value); setOpen(true); }} onBlur={() => { setOpen(false); if (!note) setText(stock?.symbol ?? ''); }}
        onKeyDown={e => {
          if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); setOpen(true); setActive(a => Math.max(0, Math.min(found.length - 1, a + (e.key === 'ArrowDown' ? 1 : -1)))); }
          else if (e.key === 'Enter') { e.preventDefault(); choose(found[active]?.symbol ?? text); }
          else if (e.key === 'Escape') setOpen(false);
        }} />
      {open && found.length > 0 && (
        <ul id="stocks" role="listbox">{found.map((s, i) => (
          <li key={s.symbol} id={`s${i}`} role="option" aria-selected={i === active} onPointerDown={e => { e.preventDefault(); choose(s.symbol); }}><b>{s.symbol}</b><span>{s.name}</span></li>
        ))}</ul>
      )}
      {error ? <p className="bad" role="alert">{error}</p>
        : <p className="note" role="status">{note || (stock && `${stock.name}. Last close ${money(stock.price, stock.currency, 2)}. Prices from ${day(stock.first)} to ${day(stock.last)}.`)}</p>}
    </div>
  );
}
