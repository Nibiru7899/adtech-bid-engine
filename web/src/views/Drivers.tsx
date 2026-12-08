import { BarList } from "../charts/BarList";
import { ChartPanel } from "../components/Panel";
import { EmptyState, ReportGate } from "../components/States";
import { Term } from "../components/Term";
import { useReport, type Summary } from "../lib/data";
import { fmtNum } from "../lib/format";
import { featureName, HIDDEN_FIELD_NOTE } from "../lib/words";

const SHAP_TIP =
  "Average size of a feature's push on each prediction, up or down, measured with SHAP in log-odds. Bigger means the model leans on it more.";

export function DriversView() {
  const [sum, retry] = useReport<Summary>("summary.json");
  return (
    <div className="view">
      <header className="view-head">
        <h1>What drives the model?</h1>
        <p className="lede">
          How much each input moves the predicted chance, averaged over test impressions. This shows what the model
          relies on, not what causes a sale.
        </p>
      </header>
      <ReportGate state={sum} retry={retry} file="summary.json" height={520}>
        {(s) => {
          const imp = [...(s.importance ?? [])].sort((a, b) => b[1] - a[1]);
          if (!imp.length) {
            return <EmptyState title="No feature importance yet" detail="Run make eval to compute SHAP values." />;
          }
          const top3 = imp.slice(0, 3).map(([f]) => featureName(f));
          return (
            <>
              <div className="callout" role="note">
                <p>
                  <strong>{top3.join(", ")}</strong> move predictions the most. {HIDDEN_FIELD_NOTE}
                </p>
              </div>
              <ChartPanel
                title="Average push on a prediction, by input"
                description={<><Term tip={SHAP_TIP}>Mean |SHAP|</Term>, larger is more influential.</>}
                chart={
                  <BarList
                    rows={imp.map(([f, v], i) => ({
                      key: f,
                      label: featureName(f),
                      value: v,
                      kind: i < 3 ? "model" : "model-soft",
                      valueLabel: fmtNum(v, 3),
                      detail: (
                        <>
                          <p className="hc-title">{featureName(f)}</p>
                          <dl>
                            <dt>Mean |SHAP|</dt>
                            <dd>{fmtNum(v, 4)}</dd>
                            <dt>Feature</dt>
                            <dd><code>{f}</code></dd>
                          </dl>
                        </>
                      ),
                    }))}
                    axisLabel="Mean |SHAP| (log-odds)"
                    tickFormat={(v) => fmtNum(v, 1)}
                    ariaLabel={`Feature importance, largest first: ${imp.slice(0, 6).map(([f, v]) => `${featureName(f)} ${fmtNum(v, 3)}`).join("; ")}. Use the Table view for all ${imp.length}.`}
                  />
                }
                table={
                  <table>
                    <caption className="sr-only">Mean absolute SHAP by feature</caption>
                    <thead>
                      <tr>
                        <th scope="col">Rank</th>
                        <th scope="col">Input</th>
                        <th scope="col">Feature name</th>
                        <th scope="col" className="num"><Term tip={SHAP_TIP}>Mean |SHAP|</Term></th>
                      </tr>
                    </thead>
                    <tbody>
                      {imp.map(([f, v], i) => (
                        <tr key={f}>
                          <td>{i + 1}</td>
                          <th scope="row">{featureName(f)}</th>
                          <td><code>{f}</code></td>
                          <td className="num">{fmtNum(v, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                }
                footnote="Computed on a sample of 50,000 test impressions with the champion LightGBM model. The model never sees the raw user ID, only counts derived from a user's past."
              />
            </>
          );
        }}
      </ReportGate>
    </div>
  );
}
