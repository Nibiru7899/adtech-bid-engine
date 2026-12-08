import { useId, useState, type ReactNode } from "react";
import { Icon } from "./Icon";

/** A titled chart with a Chart / Table switch, so every chart has a table alternative. */
export function ChartPanel({
  title,
  description,
  chart,
  table,
  legend,
  footnote,
}: {
  title: string;
  description?: ReactNode;
  chart: ReactNode;
  table: ReactNode;
  legend?: ReactNode;
  footnote?: ReactNode;
}) {
  const [view, setView] = useState<"chart" | "table">("chart");
  const hid = useId();
  return (
    <section className="panel" aria-labelledby={hid}>
      <header className="panel-head">
        <div>
          <h2 id={hid}>{title}</h2>
          {description && <p className="panel-desc">{description}</p>}
        </div>
        <div className="seg" role="group" aria-label={`Show ${title} as`}>
          <button type="button" aria-pressed={view === "chart"} onClick={() => setView("chart")}>
            <Icon name="chart" size={16} /> Chart
          </button>
          <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}>
            <Icon name="table" size={16} /> Table
          </button>
        </div>
      </header>
      {view === "chart" ? (
        <>
          {legend && <div className="legend">{legend}</div>}
          {chart}
        </>
      ) : (
        <div className="table-wrap">{table}</div>
      )}
      {footnote && <p className="footnote">{footnote}</p>}
    </section>
  );
}

export function Swatch({ kind, label }: { kind: "model" | "warn" | "grey" | "grey2" | "band" | "ref" | string; label: ReactNode }) {
  return (
    <span className="legend-item">
      <span className={`swatch swatch-${kind}`} aria-hidden="true" />
      {label}
    </span>
  );
}
