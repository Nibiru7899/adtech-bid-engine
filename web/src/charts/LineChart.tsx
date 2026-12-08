import { useState } from "react";
import { HoverCard, linear, log, niceMax, useWidth, type Scale } from "./kit";

export interface LineSeries {
  name: string;
  cls: string; // CSS class for the stroke/fill colour
  values: (number | null)[];
  marker?: "circle" | "square" | "diamond";
}

/** Category-x line chart with a crosshair tooltip; one y axis (linear or log). */
export function LineChart({
  xLabels,
  xTitle,
  yTitle,
  series,
  yFormat,
  yLog,
  ariaLabel,
}: {
  xLabels: string[];
  xTitle: string;
  yTitle: string;
  series: LineSeries[];
  yFormat: (v: number) => string;
  yLog?: number[];
  ariaLabel: string;
}) {
  const [wrapRef, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const narrow = width < 560;
  const h = narrow ? 300 : 340;
  const m = { t: 16, r: narrow ? 16 : 150, b: 48, l: 64 };
  const vals = series.flatMap((s) => s.values).filter((v): v is number => v != null);
  let y: Scale;
  if (yLog) {
    const lo = yLog.filter((t) => t <= Math.min(...vals)).pop() ?? Math.min(...vals);
    const hi = yLog.find((t) => t >= Math.max(...vals)) ?? Math.max(...vals);
    y = log(lo, hi, h - m.b, m.t, yLog);
  } else {
    y = linear(0, niceMax(Math.max(...vals)), h - m.b, m.t);
  }
  const step = (width - m.l - m.r) / Math.max(1, xLabels.length - 1);
  const x = (i: number) => m.l + i * step;

  const path = (s: LineSeries) =>
    s.values
      .map((v, i) => (v == null ? "" : `${i && s.values[i - 1] != null ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`))
      .join("");

  // End labels, nudged only if they would overlap (≥14px apart); otherwise legend carries identity.
  const ends = series
    .map((s, k) => ({ k, v: s.values[s.values.length - 1] }))
    .filter((e): e is { k: number; v: number } => e.v != null)
    .map((e) => ({ ...e, y: y(e.v) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;

  return (
    <div ref={wrapRef} className="chart" onMouseLeave={() => setHover(null)}>
      <svg width={width} height={h} role="img" aria-label={ariaLabel}>
        {y.ticks.map((t) => (
          <g key={t}>
            <line className="grid" x1={m.l} x2={width - m.r} y1={y(t)} y2={y(t)} />
            <text className="tick" x={m.l - 8} y={y(t) + 4} textAnchor="end">
              {yFormat(t)}
            </text>
          </g>
        ))}
        {xLabels.map((l, i) => (
          <text key={l} className="tick" x={x(i)} y={h - m.b + 20} textAnchor="middle">
            {l}
          </text>
        ))}
        <text className="axis-title" x={(m.l + width - m.r) / 2} y={h - 6} textAnchor="middle">
          {xTitle}
        </text>
        <text className="axis-title" transform={`translate(14 ${(m.t + h - m.b) / 2}) rotate(-90)`} textAnchor="middle">
          {yTitle}
        </text>
        {hover != null && <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={m.t} y2={h - m.b} />}
        {series.map((s) => (
          <path key={s.name} className={`series-line ${s.cls}`} d={path(s)} />
        ))}
        {series.map((s) =>
          s.values.map((v, i) => {
            if (v == null) return null;
            const cx = x(i);
            const cy = y(v);
            const cls = `dot ${s.cls}`;
            if (s.marker === "square") return <rect key={`${s.name}${i}`} className={cls} x={cx - 4} y={cy - 4} width={8} height={8} rx={1} />;
            if (s.marker === "diamond")
              return <path key={`${s.name}${i}`} className={cls} d={`M${cx},${cy - 5.5}L${cx + 5.5},${cy}L${cx},${cy + 5.5}L${cx - 5.5},${cy}Z`} />;
            return <circle key={`${s.name}${i}`} className={cls} cx={cx} cy={cy} r={4} />;
          }),
        )}
        {!narrow &&
          ends.map((e) => (
            <text key={e.k} className="end-label" x={width - m.r + 10} y={e.y + 4}>
              {series[e.k].name}
            </text>
          ))}
        {xLabels.map((_, i) => (
          <rect
            key={`hit${i}`}
            className="hit"
            x={x(i) - step / 2}
            y={m.t}
            width={Math.max(step, 24)}
            height={h - m.t - m.b}
            onMouseEnter={() => setHover(i)}
          />
        ))}
      </svg>
      {hover != null && (
        <HoverCard x={x(hover)} y={m.t} width={width}>
          <p className="hc-title">{xLabels[hover]}</p>
          <dl>
            {series.map((s) => (
              <div key={s.name} className="hc-row">
                <dt>
                  <span className={`key ${s.cls}`} aria-hidden="true" />
                  {s.name}
                </dt>
                <dd>{s.values[hover] == null ? "–" : yFormat(s.values[hover] as number)}</dd>
              </div>
            ))}
          </dl>
        </HoverCard>
      )}
    </div>
  );
}
