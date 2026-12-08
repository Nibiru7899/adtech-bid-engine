import { ReliabilityChart } from "../charts/Reliability";
import { ChartPanel, Swatch } from "../components/Panel";
import { EmptyState, ReportGate } from "../components/States";
import { Term } from "../components/Term";
import { useReport, type Curve, type ModelRow, type Stat, type Summary } from "../lib/data";
import { fmtInt, fmtNum, fmtPct } from "../lib/format";
import { METRIC_TIPS } from "../lib/words";

const sameCurve = (a: Curve, b: Curve) =>
  a.pred.length === b.pred.length && a.pred.every((v, i) => v === b.pred[i] && a.obs[i] === b.obs[i]);

export function CalibrationView() {
  const [sum, retry] = useReport<Summary>("summary.json");
  const [met, retryMet] = useReport<ModelRow[]>("metrics.json");
  return (
    <div className="view">
      <header className="view-head">
        <h1>When we say 1%, does it happen 1%?</h1>
        <p className="lede">
          A bid is only as good as its probability. Here the test impressions are sorted by predicted chance, cut into
          equal-size groups, and each group's prediction is checked against what really happened.
        </p>
      </header>
      <ReportGate state={sum} retry={retry} file="summary.json" height={460}>
        {(s) => {
          const keys = Object.keys(s.reliability);
          const champKey = keys.find((k) => k.includes("champion")) ?? keys[0];
          const rawKey = keys.find((k) => k.includes("uncalibrated"));
          if (!champKey) {
            return <EmptyState title="No calibration curve in the report" detail="Run make eval to compute it." />;
          }
          const champ = s.reliability[champKey];
          const raw = rawKey ? s.reliability[rawKey] : undefined;
          const identical = raw ? sameCurve(champ, raw) : true;
          const gaps = champ.pred.map((p, i) => Math.abs(champ.obs[i] - p));
          const worst = gaps.indexOf(Math.max(...gaps));
          const inside =champ.pred.filter((p, i) => p >= champ.lo[i] && p <= champ.hi[i]).length;
          const n = champ.pred.length;
          return (
            <>
              <div className="callout" role="note">
                <p>
                  <strong>
                    {inside} of {n} groups
                  </strong>{" "}
                  have their prediction inside the 95% range of what really happened. The biggest gap is{" "}
                  {(gaps[worst] * 100).toFixed(2)} percentage points{" "}
                  {`(group ${worst + 1}: predicted ${fmtPct(champ.pred[worst])}, really ${fmtPct(champ.obs[worst])}).`}
                  {identical && (
                    <>
                      {" "}
                      One line is drawn because the calibration bake-off chose <strong>no calibrator</strong>: the
                      champion uses LightGBM's raw probabilities, so its calibrated and uncalibrated curves are the
                      same.
                    </>
                  )}
                </p>
              </div>
              <ChartPanel
                title="Predicted chance against real conversion rate"
                description={
                  <>
                    {n} equal-size groups from {fmtInt(s.n_test)} test impressions ({fmtInt(s.positives)} sales). Both
                    axes are logarithmic so small rates stay readable.
                  </>
                }
                legend={
                  <>
                    <Swatch kind="model" label={identical ? "Champion model (calibrated = uncalibrated)" : "Champion (calibrated)"} />
                    {!identical && <Swatch kind="warn" label="Uncalibrated" />}
                    <Swatch kind="band" label="95% bootstrap range" />
                    <Swatch kind="ref" label="Perfect calibration" />
                  </>
                }
                chart={<ReliabilityChart main={champ} other={identical ? undefined : raw} />}
                table={
                  <table>
                    <caption className="sr-only">Calibration by group</caption>
                    <thead>
                      <tr>
                        <th scope="col">Group</th>
                        <th scope="col" className="num">Predicted</th>
                        <th scope="col" className="num">Really happened</th>
                        <th scope="col" className="num">95% range</th>
                        {!identical && raw && <th scope="col" className="num">Uncalibrated</th>}
                      </tr>
                    </thead>
                    <tbody>
                      {champ.pred.map((p, i) => (
                        <tr key={i}>
                          <th scope="row">{i + 1}</th>
                          <td className="num">{fmtPct(p)}</td>
                          <td className="num">{fmtPct(champ.obs[i])}</td>
                          <td className="num">
                            {fmtPct(champ.lo[i])} – {fmtPct(champ.hi[i])}
                          </td>
                          {!identical && raw && <td className="num">{fmtPct(raw.pred[i])}</td>}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                }
                footnote={
                  <>
                    Groups hold equal numbers of impressions (equal mass), so each dot carries the same weight. The range
                    comes from resampling the impressions (bootstrap).
                  </>
                }
              />
            </>
          );
        }}
      </ReportGate>

      <ReportGate state={met} retry={retryMet} file="metrics.json" height={220}>
        {(rows) =>
          rows.length === 0 ? (
            <EmptyState title="No model scorecard yet" detail="Run make eval to write reports/metrics.md." />
          ) : (
            <Scorecard rows={rows} />
          )
        }
      </ReportGate>
    </div>
  );
}

const COLS = ["NE", "ECE", "Σp/Σy", "ROC-AUC", "PR-AUC", "LogLoss"] as const;

function Scorecard({ rows }: { rows: ModelRow[] }) {
  const champ = rows.find((r) => r.model.includes("champion"));
  const ne = champ?.NE as Stat | undefined;
  const best = rows.filter((r) => !r.model.includes("LightGBM")).map((r) => r.NE as Stat | null).filter(Boolean) as Stat[];
  const bestBase = best.length ? Math.min(...best.map((b) => b.v)) : null;
  return (
    <section className="panel" aria-labelledby="score-h">
      <header className="panel-head">
        <div>
          <h2 id="score-h">How it compares with simple rules</h2>
          {ne && bestBase != null && (
            <p className="panel-desc">
              The champion's <Term tip={METRIC_TIPS.NE}>NE</Term> is {fmtNum(ne.v, 3)}, against {fmtNum(bestBase, 3)} for the
              best simple rule. Lower is better; 1 means no better than guessing the average.
            </p>
          )}
        </div>
      </header>
      <div className="table-wrap">
        <table>
          <caption className="sr-only">Test-window metrics with 95% bootstrap ranges</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              {COLS.map((c) => (
                <th scope="col" key={c} className="num">
                  <Term tip={METRIC_TIPS[c]}>{c}</Term>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.model} className={r.model.includes("champion") ? "is-model" : undefined}>
                <th scope="row">{r.model}</th>
                {COLS.map((c) => {
                  const st = r[c] as Stat | null | undefined;
                  const d = c === "Σp/Σy" ? 3 : c === "ECE" ? 5 : c === "LogLoss" ? 5 : 3;
                  return (
                    <td key={c} className="num">
                      {st ? fmtNum(st.v, d) : "–"}
                      {st?.lo != null && st.hi != null && (
                        <span className="ci">
                          {fmtNum(st.lo, d)}–{fmtNum(st.hi, d)}
                        </span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="footnote">Small grey numbers are 95% bootstrap ranges. Copied from reports/metrics.md.</p>
    </section>
  );
}
