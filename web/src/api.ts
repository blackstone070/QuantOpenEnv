export type Seen = Record<string, number>;
export type Result = { score: number; return: number; max_drawdown: number; trades: number; costs: number; value: number };
export type Span = { id: string; parent: string | null; name: string; start: number; duration: number; attributes: Record<string, string | number> };
export type Run = {
  id: string; agent: string; label: string; task: string; seed: number; status: 'running' | 'done' | 'failed' | 'stopped'; result: Result | null;
  day?: number; dates: string[]; prices: number[]; buy_and_hold: number[]; half: number[]; spans: Span[];
};
export type Play = { run_id: string; done: boolean; seen: Seen; result: Result | null };
export type RecentRun = { id: string; label: string; task: string; score: number; return: number; created: string };
type Named = { name: string; label: string };
export type Info = {
  agents: (Named & { ready: boolean })[]; tasks: Named[];
  benchmark: { seeds: number; agents: { agent: string; label: string; score: number; tasks: Record<string, { score: number; return: number; max_drawdown: number; trades: number }> }[] };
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

export const percent = (n: number, digits = 1) => `${n > 0 ? '+' : ''}${(n * 100).toFixed(digits)}%`;
export const dollars = (n: number) => `$${Math.round(n).toLocaleString('en-US')}`;
export const day = (iso: string) => new Date(iso + 'T12:00').toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });
