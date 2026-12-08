import { useState } from "react";
import type { Curve } from "../lib/data";
import { fmtPct } from "../lib/format";
import { HoverCard, log, useWidth } from "./kit";

const TICKS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5];

/**
 * Reliability diagram on log-log axes (rates span 0.1% to 23%). Equal-mass bins, so every
 * dot holds the same number of impressions. Band = 95% bootstrap range of the real rate.
 */
export function ReliabilityChart({ main, other }: { main: Curve; other?: Curve }) {
  const [wrapRef, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const h = Math.min(440, Math.max(300, width * 0.62));
  const m = { t: 12, r: 16, b: 44, l: 56 };
  const all = [...main.pred, ...main.lo, ...main.hi, ...(other ? other.pred.concat(other.obs) : [])].filter((v) => v > 0);
  const lo = Math.min(...all) * 0.8;
  const hi = Math.max(...all) * 1.25;
  const d0 = TICKS.filter((t) => t <= lo).pop() ?? lo;
  const d1 = TICKS.find((t) => t >= hi) ?? hi;
  const x = log(d0, d1, m.l, width - m.r, TICKS);
  const y = log(d0, d1, h - m.b, m.t, TICKS);
  const n = main.pred.length;

  const line = (c: Curve) => c.pred.map((p, i) => `${i ? "L" : "M"}${x(p).toFixed(1)},${y(c.obs[i]).toFixed(1)}`).join("");
  const band =
    main.pred.map((p, i) => `${i ? "L" : "M"}${x(p).toFixed(1)},${y(main.hi[i]).toFixed(1)}`).join("") +
    main.pred
      .map((_, k) => n - 1 - k)
      .map((i) => `L${x(main.pred[i]).toFixed(1)},${y(main.lo[i]).toFixed(1)}`)
      .join("") +
    "Z";

  const tickLabel = (t: number) => (t < 0.01 ? `${(t * 100).toFixed(t < 0.001 ? 2 : 1)}%` : `${Math.round(t * 100)}%`);

  return (
    <div ref={wrapRef} className="chart" onMouseLeave={() => setHover(null)}>
      <svg
        width={width}
        height={h}
        role="img"
        aria-label={`Reliability chart: ${n} groups of test impressions, predicted rate against real rate. Points near the diagonal mean the predictions are honest. Use the Table view for exact values.`}
      >
        {x.ticks.map((t) => (
          <g key={`x${t}`}>
            <line className="grid" x1={x(t)} x2={x(t)} y1={m.t} y2={h - m.b} />
            <text className="tick" x={x(t)} y={h - m.b + 18} textAnchor="middle">
              {tickLabel(t)}
            </text>
          </g>
        ))}
        {y.ticks.map((t) => (
          <g key={`y${t}`}>
            <line className="grid" x1={m.l} x2={width - m.r} y1={y(t)} y2={y(t)} />
            <text className="tick" x={m.l - 8} y={y(t) + 4} textAnchor="end">
              {tickLabel(t)}
            </text>
          </g>
        ))}
        <text className="axis-title" x={(m.l + width - m.r) / 2} y={h - 6} textAnchor="middle">
          What the model predicted
        </text>
        <text className="axis-title" transform={`translate(14 ${(m.t + h - m.b) / 2}) rotate(-90)`} textAnchor="middle">
          What really happened
        </text>
        <line className="ref-line" x1={x(d0)} y1={y(d0)} x2={x(d1)} y2={y(d1)} />
        <text className="ref-label" x={x(d1) - 6} y={y(d1) + 16} textAnchor="end">
          Perfect calibration
        </text>
        <path className="band band-model" d={band} />
        {other && <path className="series-line series-warn" d={line(other)} />}
        <path className="series-line series-model" d={line(main)} />
        {main.pred.map((p, i) => (
          <circle key={i} className={`dot dot-model${hover === i ? " is-hover" : ""}`} cx={x(p)} cy={y(main.obs[i])} r={4} />
        ))}
        {main.pred.map((p, i) => (
          <circle
            key={`hit${i}`}
            className="hit"
            cx={x(p)}
            cy={y(main.obs[i])}
            r={12}
            onMouseEnter={() => setHover(i)}
          />
        ))}
      </svg>
      {hover != null && (
        <HoverCard x={x(main.pred[hover])} y={Math.max(0, y(main.obs[hover]) - 118)} width={width}>
          <p className="hc-title">Group {hover + 1} of {n}</p>
          <dl>
            <dt>Predicted</dt>
            <dd>{fmtPct(main.pred[hover])}</dd>
            <dt>Really happened</dt>
            <dd>{fmtPct(main.obs[hover])}</dd>
            <dt>95% range</dt>
            <dd>
              {fmtPct(main.lo[hover])} – {fmtPct(main.hi[hover])}
            </dd>
          </dl>
        </HoverCard>
      )}
    </div>
  );
}
