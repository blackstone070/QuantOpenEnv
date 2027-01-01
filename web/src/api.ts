export type Seen = Record<string, number>;
export type Result = { score: number; return: number; hold_return: number; max_drawdown: number; sharpe: number | null; trades: number; costs: number; value: number };
export type Span = { id: string; parent: string | null; name: string; start: number; duration: number; attributes: Record<string, string | number> };
export type Run = {
  id: string; agent: string; label: string; symbol: string; name: string; currency: string; period: string; seed: number; status: 'running' | 'done' | 'failed' | 'stopped'; result: Result | null;
  day?: number; dates: string[]; buy_and_hold: number[]; half: number[]; spans: Span[];
};
export type Play = { run_id: string; done: boolean; seen: Seen; result: Result | null };
export type RecentRun = { id: string; label: string; symbol: string; period: string; score: number; return: number; created: string };
export type Stock = { symbol: string; name: string; currency: string; first: string; last: string; price: number; periods: string[] };
export type Summary = { score: number; low: number; high: number; return: number; max_drawdown: number; beat_hold: number; trades: number };
export type Comparison = { symbol: string; name: string; windows: number; through: string; agents: (Summary & { agent: string; label: string })[] };
type Named = { name: string; label: string };
export type Info = {
  agents: (Named & { ready: boolean })[]; periods: Named[]; stocks: { symbol: string; name: string }[];
  benchmark: { stocks: string[]; windows: Record<string, number>; agents: { agent: string; label: string; score: number; periods: Record<string, Summary> }[] };
};

export async function call<T>(path: string, body?: object): Promise<T> {
  let reply: Response;
  try {
    reply = await fetch(`/api/${path}`, body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw Error('The server cannot be reached. Check your connection, then try again.');
  }
  const data = await reply.json().catch(() => null);
  if (!reply.ok) throw Error(typeof data?.detail === 'string' ? data.detail : 'Something went wrong on the server. Try again in a minute.');
  return data as T;
}

export function percent(n: number, digits = 1) {
  const text = (Math.abs(n) * 100).toFixed(digits);
  return `${+text === 0 ? '' : n > 0 ? '+' : '-'}${text}%`;
}
export function money(n: number, currency: string, digits = 0) {
  try {
    return new Intl.NumberFormat('en-IN', { style: 'currency', currency, currencyDisplay: 'narrowSymbol', minimumFractionDigits: digits, maximumFractionDigits: digits }).format(n);
  } catch { return `${n.toFixed(digits)} ${currency}`; }  // Yahoo uses a few codes that are not official, such as GBp
}
export const day = (iso: string) => new Date(iso + 'T12:00').toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });
