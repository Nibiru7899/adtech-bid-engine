import { BarList, type BarRow } from "../charts/BarList";
import { LineChart, type LineSeries } from "../charts/LineChart";
import { ChartPanel, Swatch } from "../components/Panel";
import { EmptyState, ReportGate } from "../components/States";
import { Term } from "../components/Term";
import { useReport, type MoneyRow, type Summary } from "../lib/data";
import { fmtAmount, fmtInt, fmtNum, fmtSigned } from "../lib/format";

const TIPS = {
  profit: "Value of the sales we won minus what we paid for the impressions we won, in dataset units.",
  roi: "Profit divided by spend. 1.20 means every unit spent returned 1.20 units of profit.",
  wins: "How many logged impressions the strategy would have bought (bid at least the price paid).",
  spend: "Total price paid for the impressions won.",
  eu: "Expected utility: profit expected on average when the winning price is uncertain, instead of using the one price in the log.",
  sigma: "How unpredictable the winning price is. A higher σ means rival prices scatter more widely around the logged price.",
};

export function policyName(p: string): string {
  const m = p.match(/^(champion|uncalibrated) s=([\d.]+)$/);
  if (m) {
    const s = Number(m[2]);
    return `${m[1] === "champion" ? "Our model" : "Uncalibrated model"}, bids at ${s}×`;
  }
  if (p === "bid the logged cost") return "Copy the price that was paid";
  if (p.startsWith("flat bid")) return "Same bid for every impression";
  return p;
}

const isModel = (p: string) => p.startsWith("champion");
const same = (a: MoneyRow, b: MoneyRow) => a.wins === b.wins && a.profit === b.profit && a.spend === b.spend;

export function MoneyView() {
  const [sum, retry] = useReport<Summary>("summary.json");
  return (
    <div className="view">
      <header className="view-head">
        <h1>Which bidding strategy earns the most?</h1>
        <p className="lede">
          Each strategy is replayed on the logged test auctions. It wins an impression when its bid is at least the
          price that was paid, and earns the value of any sale that follows.
        </p>
      </header>
      <ReportGate state={sum} retry={retry} file="summary.json" height={420}>
        {(s) => {
          if (!s.money?.length) {
            return <EmptyState title="No replay results yet" detail="Run make eval to replay the strategies." />;
          }
          // Drop "uncalibrated" rows that are exact copies of the champion row with the same multiplier.
          const dupes = s.money.filter((r) => {
            if (!r.policy.startsWith("uncalibrated")) return false;
            const twin = s.money.find((c) => c.policy === r.policy.replace("uncalibrated", "champion"));
            return twin ? same(twin, r) : false;
          });
          const rows = s.money.filter((r) => !dupes.includes(r)).sort((a, b) => b.profit - a.profit);
          const best = rows[0];
          const flat = rows.find((r) => r.policy.startsWith("flat bid"));
          const copy = rows.find((r) => r.policy === "bid the logged cost");

          const bars: BarRow[] = rows.map((r) => ({
            key: r.policy,
            label: policyName(r.policy),
            value: r.profit,
            kind: isModel(r.policy) ? (r.policy.endsWith("s=1.0") ? "model" : "model-soft") : "grey",
            valueLabel: fmtSigned(r.profit, 2),
            detail: (
              <>
                <p className="hc-title">{policyName(r.policy)}</p>
                <dl>
                  <dt>Profit</dt>
                  <dd>{fmtSigned(r.profit, 2)}</dd>
                  <dt>Return on spend</dt>
                  <dd>{fmtNum(r.roi, 2)}</dd>
                  <dt>Impressions won</dt>
                  <dd>{fmtInt(r.wins)}</dd>
                  <dt>Spend</dt>
                  <dd>{fmtNum(r.spend, 2)}</dd>
                </dl>
              </>
            ),
          }));

          const euKeys = Object.keys(s.eu ?? {});
          const euDupes = euKeys.filter((k) => {
            if (!k.startsWith("uncalibrated")) return false;
            const twin = s.eu[k.replace("uncalibrated", "champion")];
            return twin && Object.keys(twin).every((sg) => twin[sg] === s.eu[k][sg]);
          });
          const shown = euKeys.filter((k) => !euDupes.includes(k));
          const sigmas = shown.length ? Object.keys(s.eu[shown[0]]).sort((a, b) => Number(a) - Number(b)) : [];
          const greyCls = ["series-grey", "series-grey2", "series-grey3"];
          const markers: LineSeries["marker"][] = ["square", "diamond", "circle"];
          let g = 0;
          const series: LineSeries[] = shown.map((k) => {
            if (isModel(k)) return { name: policyName(k), cls: "series-model", values: sigmas.map((sg) => s.eu[k][sg]), marker: "circle" };
            const cls = k.startsWith("uncalibrated") ? "series-warn" : greyCls[g % 3];
            const marker = markers[g++ % 3];
            return { name: policyName(k), cls, values: sigmas.map((sg) => s.eu[k][sg]), marker };
          });
          const champEu = shown.find(isModel);
          const euWins = champEu
            ? sigmas.every((sg) => shown.every((k) => k === champEu || s.eu[champEu][sg] >= s.eu[k][sg]))
            : false;

          return (
            <>
              <div className="callout" role="note">
                <p>
                  <strong>{policyName(best.policy)}</strong> earns the most: {fmtSigned(best.profit, 2)} units of{" "}
                  <Term tip={TIPS.profit}>profit</Term>
                  {flat && <>, against {fmtSigned(flat.profit, 2)} for the same bid everywhere</>}
                  {copy && <> and {fmtSigned(copy.profit, 2)} for copying the price paid</>}.
                  {dupes.length > 0 && (
                    <> The uncalibrated model gives identical results because the champion uses no calibrator.</>
                  )}
                </p>
              </div>

              <ChartPanel
                title="Profit by strategy"
                description="Replay on logged test auctions. Blue bars are our model at different bid multipliers."
                chart={
                  <BarList
                    rows={bars}
                    axisLabel="Profit (dataset units)"
                    tickFormat={(v) => fmtAmount(v)}
                    ariaLabel={`Profit by strategy. ${rows.map((r) => `${policyName(r.policy)}: ${fmtSigned(r.profit, 2)}`).join("; ")}.`}
                  />
                }
                table={
                  <table>
                    <caption className="sr-only">Replay results by strategy</caption>
                    <thead>
                      <tr>
                        <th scope="col">Strategy</th>
                        <th scope="col" className="num"><Term tip={TIPS.profit}>Profit</Term></th>
                        <th scope="col" className="num"><Term tip={TIPS.roi}>Return on spend</Term></th>
                        <th scope="col" className="num"><Term tip={TIPS.wins}>Impressions won</Term></th>
                        <th scope="col" className="num"><Term tip={TIPS.spend}>Spend</Term></th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((r) => (
                        <tr key={r.policy} className={isModel(r.policy) ? "is-model" : undefined}>
                          <th scope="row">
                            {policyName(r.policy)}
                            <span className="ci">{r.policy}</span>
                          </th>
                          <td className="num">{fmtSigned(r.profit, 2)}</td>
                          <td className="num">{fmtNum(r.roi, 2)}</td>
                          <td className="num">{fmtInt(r.wins)}</td>
                          <td className="num">{fmtNum(r.spend, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                }
                footnote={
                  <>
                    The log only contains auctions someone already won, so a replay can only skip impressions, never
                    win new ones. Read these as a ranking of strategies, not a forecast. Amounts are dataset units:
                    Criteo transformed the real prices and order values.
                  </>
                }
              />

              {series.length > 0 && (
                <ChartPanel
                  title="Does the ranking survive an uncertain market?"
                  description={
                    <>
                      <Term tip={TIPS.eu}>Expected utility</Term> at four levels of{" "}
                      <Term tip={TIPS.sigma}>price uncertainty (σ)</Term>.{" "}
                      {euWins
                        ? "Our model stays on top at every level tested."
                        : "The order changes at some levels; check the table."}
                    </>
                  }
                  legend={series.map((sr) => (
                    <Swatch key={sr.name} kind={sr.cls.replace("series-", "")} label={sr.name} />
                  ))}
                  chart={
                    <LineChart
                      xLabels={sigmas.map((sg) => `σ = ${sg}`)}
                      xTitle="Price uncertainty (σ)"
                      yTitle="Expected utility (units)"
                      series={series}
                      yFormat={(v) => fmtAmount(v)}
                      ariaLabel={`Expected utility by price uncertainty for ${series.map((x) => x.name).join(", ")}. Use the Table view for values.`}
                    />
                  }
                  table={
                    <table>
                      <caption className="sr-only">Expected utility by σ</caption>
                      <thead>
                        <tr>
                          <th scope="col">Strategy</th>
                          {sigmas.map((sg) => (
                            <th scope="col" key={sg} className="num">σ = {sg}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {shown.map((k) => (
                          <tr key={k} className={isModel(k) ? "is-model" : undefined}>
                            <th scope="row">{policyName(k)}</th>
                            {sigmas.map((sg) => (
                              <td key={sg} className="num">{fmtNum(s.eu[k][sg], 2)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  }
                  footnote="The market price is assumed to follow a log-normal curve centred on the logged price. That shape is an assumption, which is why several σ values are shown."
                />
              )}
            </>
          );
        }}
      </ReportGate>
    </div>
  );
}
