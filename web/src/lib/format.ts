const int = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export const fmtInt = (n: number) => int.format(n);

/** Percent with sensible precision for rare-event rates (0.20%, 2.68%, 23.2%). */
export function fmtPct(x: number, digits?: number): string {
  const v = x * 100;
  const d = digits ?? (Math.abs(v) < 1 ? 2 : Math.abs(v) < 10 ? 2 : 1);
  return `${v.toFixed(d)}%`;
}

/** Small dataset-unit amounts: 3 significant digits, no scientific notation. */
export function fmtAmount(x: number, sig = 3): string {
  if (x === 0) return "0";
  if (!Number.isFinite(x)) return "–";
  const abs = Math.abs(x);
  if (abs >= 1000) return int.format(x);
  if (abs >= 1) return x.toLocaleString("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
  return x.toLocaleString("en-US", { maximumSignificantDigits: sig, maximumFractionDigits: 12 });
}

export function fmtMs(x: number | null): string {
  if (x == null) return "–";
  return `${x < 10 ? x.toFixed(2) : x.toFixed(1)} ms`;
}

export function fmtNum(x: number, d = 3): string {
  return x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}

export function fmtSigned(x: number, d = 2): string {
  const s = fmtNum(Math.abs(x), d);
  return x < 0 ? `−${s}` : s;
}

/** Day and time inside the 30-day log (timestamps are seconds since the log started). */
export function fmtLogTime(ts: number): string {
  const day = Math.floor(ts / 86400);
  const secs = ts % 86400;
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  return `Day ${day}, ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}
