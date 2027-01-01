import { useEffect, useRef, useState } from 'react';

export type Line = { name: string; color: string; values: number[]; dashed?: boolean };
type Props = { lines: Line[]; days: number; marks?: number[]; shares?: number[]; picked?: number; onPick?: (day: number) => void; format: (n: number) => string; label: string };

/** Line chart with trade marks and, below it, the share held in the stock each day. */
export function Chart({ lines, days, marks = [], shares, picked, onPick, format, label }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    watch.observe(box.current!);
    return () => watch.disconnect();
  }, []);

  const top = 12, height = 250, left = 70, right = width - 10, strip = height + 34;
  const all = lines.flatMap(line => line.values);
  const low = Math.min(...all), high = Math.max(...all), room = (high - low) * 0.06 || 1;
  const x = (day: number) => left + (day / days) * (right - left);
  const y = (value: number) => top + (1 - (value - low + room) / (high - low + 2 * room)) * (height - top);
  const pick = (clientX: number) => {
    const from = box.current!.getBoundingClientRect().left;
    onPick?.(Math.max(0, Math.min(days, Math.round(((clientX - from - left) / (right - left)) * days))));
  };

  return (
    <div ref={box} className="chart">
      {width > 120 && (
        <svg role="img" aria-label={label} height={shares ? strip + 46 : height + 26} className={onPick ? 'pick' : ''}
          onPointerDown={e => { if (onPick) { e.currentTarget.setPointerCapture(e.pointerId); pick(e.clientX); } }}
          onPointerMove={e => e.buttons && pick(e.clientX)}>
          {[low, (low + high) / 2, high].map((value, i) => (
            <g key={i}><path d={`M${left} ${y(value)}H${right}`} className="grid" /><text x={left - 8} y={y(value) + 4} textAnchor="end">{format(value)}</text></g>
          ))}
          {lines.map(line => (
            <path key={line.name} d={'M' + line.values.map((v, i) => `${x(i)} ${y(v)}`).join('L')} fill="none" stroke={line.color} strokeWidth={line.dashed ? 1.5 : 2.5} strokeDasharray={line.dashed ? '4 5' : undefined} strokeLinejoin="round" />
          ))}
          {marks.map(day => <circle key={day} cx={x(day)} cy={y(lines[0].values[day])} r="4.5" className="mark" />)}
          {shares?.map((share, i) => {
            const wide = (right - left) / days;
            return share > 0.005 && <rect key={i} x={x(i)} width={Math.max(1, wide - 1)} y={strip + 26 * (1 - share)} height={26 * share} className="share" />;
          })}
          {shares && <><path d={`M${left} ${strip + 26}H${right}`} className="grid" /><text x={left - 8} y={strip + 18} textAnchor="end">Held</text></>}
          {picked !== undefined && <path d={`M${x(picked)} ${top}V${shares ? strip + 26 : height}`} className="cursor" />}
          <text x={left} y={shares ? strip + 43 : height + 20}>Day 0</text>
          <text x={right} y={shares ? strip + 43 : height + 20} textAnchor="end">Day {days}</text>
        </svg>
      )}
    </div>
  );
}
