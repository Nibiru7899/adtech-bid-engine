import { useState, type ReactNode } from "react";
import { HoverCard, hbarPath, linear, niceMax, useWidth } from "./kit";

export interface BarRow {
  key: string;
  label: string;
  value: number;
  kind: "model" | "grey" | "model-soft";
  valueLabel: string;
  detail?: ReactNode;
}

/** Horizontal bars, one baseline (handles small negatives), value at the tip. */
export function BarList({
  rows,
  axisLabel,
  tickFormat,
  ariaLabel,
}: {
  rows: BarRow[];
  axisLabel: string;
  tickFormat: (v: number) => string;
  ariaLabel: string;
}) {
  const [wrapRef, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const narrow = width < 560;
  const labelW = narrow ? 0 : Math.min(260, width * 0.36);
  const rowH = narrow ? 52 : 34;
  const barH = 18;
  const m = { t: 8, r: 72, b: 36, l: labelW + 8 };
  const h = m.t + rows.length * rowH + m.b;
  const minV = Math.min(0, ...rows.map((r) => r.value));
  const maxV = niceMax(Math.max(...rows.map((r) => r.value)));
  const x = linear(minV < 0 ? Math.min(minV, -maxV * 0.04) : 0, maxV, m.l, width - m.r);
  const ticks = x.ticks.filter((t) => t >= 0);

  return (
    <div ref={wrapRef} className="chart" onMouseLeave={() => setHover(null)}>
      <svg width={width} height={h} role="img" aria-label={ariaLabel}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid" x1={x(t)} x2={x(t)} y1={m.t} y2={h - m.b} />
            <text className="tick" x={x(t)} y={h - m.b + 18} textAnchor="middle">
              {tickFormat(t)}
            </text>
          </g>
        ))}
        <text className="axis-title" x={(m.l + width - m.r) / 2} y={h - 2} textAnchor="middle">
          {axisLabel}
        </text>
        {rows.map((r, i) => {
          const top = m.t + i * rowH;
          const by = narrow ? top + 24 : top + (rowH - barH) / 2;
          const tip = x(r.value);
          return (
            <g key={r.key} onMouseEnter={() => setHover(i)}>
              <rect className="hit" x={0} y={top} width={width} height={rowH} />
              <text
                className={`bar-label${r.kind === "model" ? " strong" : ""}`}
                x={narrow ? m.l : labelW}
                y={narrow ? top + 16 : by + barH / 2 + 4}
                textAnchor={narrow ? "start" : "end"}
              >
                {r.label}
              </text>
              <path className={`bar bar-${r.kind}${hover === i ? " is-hover" : ""}`} d={hbarPath(x(0), tip, by, barH)} />
              <text className="bar-value" x={Math.max(tip, x(0)) + 6} y={by + barH / 2 + 4}>
                {r.valueLabel}
              </text>
            </g>
          );
        })}
        <line className="baseline" x1={x(0)} x2={x(0)} y1={m.t} y2={h - m.b} />
      </svg>
      {hover != null && rows[hover].detail && (
        <HoverCard x={Math.min(x(Math.max(rows[hover].value, 0)), width - 120)} y={m.t + hover * rowH + rowH} width={width}>
          {rows[hover].detail}
        </HoverCard>
      )}
    </div>
  );
}
