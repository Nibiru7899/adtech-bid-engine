import { LineChart, type LineSeries } from "../charts/LineChart";
import { ChartPanel, Swatch } from "../components/Panel";
import { EmptyState, ReportGate } from "../components/States";
import { Term } from "../components/Term";
import { useReport, type Latency } from "../lib/data";
import { fmtInt, fmtMs, fmtPct } from "../lib/format";

const TIPS = {
  p50: "Half of all answers were faster than this.",
  p95: "95 out of 100 answers were faster than this.",
  p99: "99 out of 100 answers were faster than this. Ad exchanges usually judge bidders here.",
  p999: "999 out of 1,000 answers were faster than this: the rare slow tail.",
  rps: "Requests per second the load generator actually sent at a fixed arrival rate.",
  err: "Share of requests that failed or returned an error.",
};
const PCTS = [
  { key: "p50", label: "p50" },
  { key: "p95", label: "p95" },
  { key: "p99", label: "p99" },
  { key: "p999", label: "p99.9" },
] as const;
const RAMP = ["series-load1", "series-load2", "series-load3"];

export function SpeedView() {
  const [lat, retry] = useReport<Latency>("latency.json");
  return (
    <div className="view">
      <header className="view-head">
        <h1>How fast does it answer under load?</h1>
        <p className="lede">
          The bid service was hit at a fixed rate of requests per second, in steps, while measuring how long each
          answer took from the client's side.
        </p>
      </header>
      <ReportGate state={lat} retry={retry} file="latency.json" height={380}>
        {({ steps, hardware }) => {
          if (!steps.length) {
            return (
              <EmptyState
                title="No load test results yet"
                detail={
                  <>
                    Start the service with <code>make serve</code>, then run <code>make loadtest</code> to write{" "}
                    <code>reports/k6/</code>. Restart the app to load them.
                  </>
                }
              />
            );
          }
          const sorted = [...steps].sort((a, b) => a.target_rps - b.target_rps);
          const top = sorted[sorted.length - 1];
          const series: LineSeries[] = sorted.map((st, i) => ({
            name: `${fmtInt(st.target_rps)} req/s`,
            cls: RAMP[Math.min(i, RAMP.length - 1)],
            values: PCTS.map((p) => st[p.key]),
            marker: "circle",
          }));
          const anyErr = sorted.some((st) => (st.error_rate ?? 0) > 0);
          return (
            <>
              <div className="callout" role="note">
                <p>
                  At <strong>{fmtInt(Math.round(top.achieved_rps ?? top.target_rps))} requests a second</strong>,{" "}
                  <Term tip={TIPS.p99}>99%</Term> of answers came back within <strong>{fmtMs(top.p99)}</strong>
                  {top.error_rate != null && <>, with {top.error_rate === 0 ? "no errors" : `${fmtPct(top.error_rate)} errors`}</>}.
                  {top.p999 != null && top.p99 != null && top.p999 > top.p99 * 3 && (
                    <> The slowest 1 in 1,000 took up to {fmtMs(top.p999)}: the tail grows first as load rises.</>
                  )}
                </p>
              </div>
              <ChartPanel
                title="Response time by percentile and load"
                description="Each line is one load step. Further right is the slower tail of answers. The time axis is logarithmic."
                legend={series.map((sr) => <Swatch key={sr.name} kind={sr.cls.replace("series-", "")} label={sr.name} />)}
                chart={
                  <LineChart
                    xLabels={PCTS.map((p) => p.label)}
                    xTitle="Share of answers faster than this (percentile)"
                    yTitle="Response time"
                    series={series}
                    yLog={[1, 2, 5, 10, 20, 50, 100, 200, 500]}
                    yFormat={(v) => (v >= 1 ? `${v} ms` : fmtMs(v))}
                    ariaLabel={`Response time percentiles for ${series.map((x) => x.name).join(", ")}. Use the Table view for exact values.`}
                  />
                }
                table={
                  <table>
                    <caption className="sr-only">Latency by load step</caption>
                    <thead>
                      <tr>
                        <th scope="col">Load step</th>
                        <th scope="col" className="num"><Term tip={TIPS.rps}>Achieved req/s</Term></th>
                        {PCTS.map((p) => (
                          <th key={p.key} scope="col" className="num"><Term tip={TIPS[p.key]}>{p.label}</Term></th>
                        ))}
                        <th scope="col" className="num"><Term tip={TIPS.err}>Errors</Term></th>
                        <th scope="col" className="num">Requests</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sorted.map((st) => (
                        <tr key={st.step}>
                          <th scope="row">{fmtInt(st.target_rps)} req/s</th>
                          <td className="num">{st.achieved_rps == null ? "–" : st.achieved_rps.toFixed(1)}</td>
                          {PCTS.map((p) => (
                            <td key={p.key} className="num">{fmtMs(st[p.key])}</td>
                          ))}
                          <td className="num">{st.error_rate == null ? "–" : fmtPct(st.error_rate)}</td>
                          <td className="num">{st.requests == null ? "–" : fmtInt(st.requests)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                }
                footnote={
                  <>
                    Measured with k6 at a constant arrival rate, so slow answers can't hide by slowing the test down.
                    Service in Docker Compose with Redis on one laptop{hardware ? ` (${hardware})` : ""}.{" "}
                    {anyErr ? "Some steps had errors; see the table." : "No step returned errors."}
                  </>
                }
              />
            </>
          );
        }}
      </ReportGate>
    </div>
  );
}
