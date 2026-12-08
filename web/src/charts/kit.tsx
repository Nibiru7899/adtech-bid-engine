import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";

/** Track an element's content width so SVG charts draw at real pixels (crisp hairlines). */
export function useWidth<T extends HTMLElement>(fallback = 640): [RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setW(Math.max(260, Math.floor(entry.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export type Scale = ((v: number) => number) & { ticks: number[] };

export function linear(d0: number, d1: number, r0: number, r1: number, count = 5): Scale {
  const span = d1 - d0 || 1;
  const f = ((v: number) => r0 + ((v - d0) / span) * (r1 - r0)) as Scale;
  f.ticks = niceTicks(d0, d1, count);
  return f;
}

export function log(d0: number, d1: number, r0: number, r1: number, ticks: number[]): Scale {
  const l0 = Math.log10(d0);
  const l1 = Math.log10(d1);
  const f = ((v: number) => r0 + ((Math.log10(Math.max(v, d0 / 10)) - l0) / (l1 - l0)) * (r1 - r0)) as Scale;
  f.ticks = ticks.filter((t) => t >= d0 * 0.999 && t <= d1 * 1.001);
  return f;
}

export function niceTicks(lo: number, hi: number, count = 5): number[] {
  const span = hi - lo;
  if (span <= 0) return [lo];
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) ?? mag * 10;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
  return out;
}

export function niceMax(v: number): number {
  const t = niceTicks(0, v, 5);
  const last = t[t.length - 1];
  if (last >= v) return last;
  return last + (t[1] - t[0]);
}

/** Absolute-positioned hover card inside a chart wrapper (the wrapper is position: relative). */
export function HoverCard({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  const cardW = 220;
  const left = Math.min(Math.max(x - cardW / 2, 0), Math.max(0, width - cardW));
  return (
    <div className="hovercard" style={{ left, top: y, width: cardW }} aria-hidden="true">
      {children}
    </div>
  );
}

/** 4px rounded data-end, square at the baseline. Horizontal bar from x0 to x1 (either side). */
export function hbarPath(x0: number, x1: number, y: number, h: number, r = 4): string {
  const w = Math.abs(x1 - x0);
  if (w < 0.5) return "";
  const rr = Math.min(r, w, h / 2);
  if (x1 >= x0) {
    return `M${x0},${y}H${x1 - rr}Q${x1},${y} ${x1},${y + rr}V${y + h - rr}Q${x1},${y + h} ${x1 - rr},${y + h}H${x0}Z`;
  }
  return `M${x0},${y}H${x1 + rr}Q${x1},${y} ${x1},${y + rr}V${y + h - rr}Q${x1},${y + h} ${x1 + rr},${y + h}H${x0}Z`;
}
