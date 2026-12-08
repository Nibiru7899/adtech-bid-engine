import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Icon } from "../components/Icon";
import { ReportGate, EmptyState } from "../components/States";
import { Term } from "../components/Term";
import { API_URL, bidFor, useReport, type Example, type Summary } from "../lib/data";
import { fmtAmount, fmtInt, fmtLogTime, fmtPct } from "../lib/format";
import { HIDDEN_FIELD_NOTE, reasonText } from "../lib/words";

interface LiveAnswer {
  bid: number;
  p: number;
  fallback: boolean;
  model_version: string;
  latency_ms: number;
}
type Live =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ok"; data: LiveAnswer; roundTripMs: number }
  | { status: "error"; kind: "offline" | "http" | "timeout"; message: string };

const TIPS = {
  chance: "The model's estimate that this impression leads to an attributed sale (a sale credited to this ad).",
  bid: "What we would offer for this impression: order value × chance × multiplier, kept between 0 and the cap.",
  cost: "What the winning bidder actually paid for this impression in the log.",
  cpo: "What one sale is worth to the advertiser, in dataset units (Criteo transformed the real amounts).",
  multiplier: "Scales every bid up or down. 1× bids exactly the expected value of the impression.",
  cap: "The highest bid we ever send: the 99th percentile of logged prices. It stops a model bug from becoming unlimited spend.",
};

export function PriceView() {
  const [ex, retryEx] = useReport<Example[]>("examples.json");
  const [sum, retrySum] = useReport<Summary>("summary.json");
  return (
    <div className="view">
      <header className="view-head">
        <h1>Price an impression</h1>
        <p className="lede">
          Pick a real test impression and see what the model thinks it is worth, why, and whether the bid would
          have won it.
        </p>
      </header>
      <ReportGate state={ex} retry={retryEx} file="examples.json" height={520}>
        {(examples) => (
          <ReportGate state={sum} retry={retrySum} file="summary.json" height={520}>
            {(summary) =>
              examples.length === 0 ? (
                <EmptyState
                  title="No example impressions yet"
                  detail={
                    <>
                      This screen prices impressions saved by the evaluation run. Run <code>make eval</code> to write{" "}
                      <code>reports/ui_examples.csv</code>, then restart the app.
                    </>
                  }
                />
              ) : (
                <Pricer examples={examples} cap={summary.cap} />
              )
            }
          </ReportGate>
        )}
      </ReportGate>
    </div>
  );
}

function Pricer({ examples, cap }: { examples: Example[]; cap: number }) {
  const [onlyConverted, setOnlyConverted] = useState(false);
  const list = useMemo(() => (onlyConverted ? examples.filter((e) => e.y === 1) : examples), [examples, onlyConverted]);
  const [idx, setIdx] = useState(0);
  const [s, setS] = useState(1);
  const [live, setLive] = useState<Live>({ status: "idle" });
  const abortRef = useRef<AbortController | null>(null);
  const selId = useId();
  const sliderId = useId();

  const safeIdx = Math.min(idx, Math.max(0, list.length - 1));
  const e = list[safeIdx];

  useEffect(() => {
    abortRef.current?.abort();
    setLive({ status: "idle" });
  }, [e?.id]);

  if (!e) {
    return (
      <EmptyState
        title="No impressions match"
        detail="None of the saved impressions converted. Clear the filter to see all of them."
      />
    );
  }

  const bid = bidFor(e.cpo, e.p, s, cap);
  const wins = bid >= e.cost;
  const clipped = e.cpo * e.p * s > cap;
  const scale = Math.max(bid, e.cost, cap * 0.02) * 1.15;

  async function scoreLive() {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const timer = window.setTimeout(() => ctrl.abort("timeout"), 5000);
    setLive({ status: "loading" });
    const t0 = performance.now();
    try {
      const r = await fetch(`${API_URL}/bid`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ timestamp: e.timestamp, uid: 0, campaign: e.campaign, cpo: e.cpo }),
        signal: ctrl.signal,
      });
      if (!r.ok) {
        let detail = `HTTP ${r.status}`;
        try {
          const j = (await r.json()) as { detail?: unknown };
          if (j.detail) detail += `: ${typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail).slice(0, 200)}`;
        } catch {
          /* body was not JSON */
        }
        setLive({ status: "error", kind: "http", message: detail });
        return;
      }
      const data = (await r.json()) as LiveAnswer;
      setLive({ status: "ok", data, roundTripMs: performance.now() - t0 });
    } catch (err) {
      if (ctrl.signal.aborted && ctrl.signal.reason !== "timeout") return; // superseded
      setLive({
        status: "error",
        kind: ctrl.signal.reason === "timeout" ? "timeout" : "offline",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      window.clearTimeout(timer);
    }
  }

  const go = (d: number) => setIdx((safeIdx + d + list.length) % list.length);

  return (
    <div className="price-grid">
      <section className="panel controls" aria-label="Choose an impression">
        <div className="field">
          <label htmlFor={selId}>Impression</label>
          <select id={selId} value={safeIdx} onChange={(ev) => setIdx(Number(ev.target.value))}>
            {list.map((x, i) => (
              <option key={x.id} value={i}>
                #{x.id + 1} · campaign {x.campaign} · {fmtPct(x.p)} chance{x.y ? " · converted" : ""}
              </option>
            ))}
          </select>
          <div className="btn-row">
            <button type="button" className="btn btn-quiet" onClick={() => go(-1)} aria-label="Previous impression">
              <Icon name="prev" size={16} /> Previous
            </button>
            <button type="button" className="btn btn-quiet" onClick={() => go(1)} aria-label="Next impression">
              Next <Icon name="next" size={16} />
            </button>
            <button
              type="button"
              className="btn btn-quiet"
              onClick={() => setIdx(Math.floor(Math.random() * list.length))}
            >
              <Icon name="shuffle" size={16} /> Random
            </button>
          </div>
          <label className="check">
            <input
              type="checkbox"
              checked={onlyConverted}
              onChange={(ev) => {
                setOnlyConverted(ev.target.checked);
                setIdx(0);
              }}
            />
            Only impressions that led to a sale ({examples.filter((x) => x.y === 1).length} of {examples.length})
          </label>
        </div>

        <dl className="facts">
          <dt>When</dt>
          <dd>{fmtLogTime(e.timestamp)}</dd>
          <dt>Campaign</dt>
          <dd>{e.campaign}</dd>
          <dt>
            <Term tip={TIPS.cpo}>Value of a sale</Term>
          </dt>
          <dd className="num">{fmtAmount(e.cpo)}</dd>
          <dt>What happened</dt>
          <dd>{e.y ? "Led to an attributed sale" : "No attributed sale"}</dd>
        </dl>

        <div className="field">
          <div className="field-row">
            <label htmlFor={sliderId}>
              <Term tip={TIPS.multiplier}>Bid multiplier</Term>
            </label>
            <output htmlFor={sliderId} className="num strong">
              {s.toFixed(2)}×
            </output>
          </div>
          <input
            id={sliderId}
            type="range"
            min={0.25}
            max={3}
            step={0.05}
            value={s}
            onChange={(ev) => setS(Number(ev.target.value))}
            aria-valuetext={`${s.toFixed(2)} times`}
          />
          <div className="range-scale" aria-hidden="true">
            <span>0.25×</span>
            <span>1×</span>
            <span>3×</span>
          </div>
          {s !== 1 && (
            <button type="button" className="link" onClick={() => setS(1)}>
              Reset to 1×
            </button>
          )}
        </div>
      </section>

      <div className="price-main">
        <section className="panel" aria-labelledby="answer-h">
          <h2 id="answer-h" className="sr-only">
            The model's answer
          </h2>
          <div className="figures">
            <div className="figure">
              <p className="figure-label">
                <Term tip={TIPS.chance}>Chance of a sale</Term>
              </p>
              <p className="figure-value">{fmtPct(e.p)}</p>
            </div>
            <div className="figure">
              <p className="figure-label">
                <Term tip={TIPS.bid}>Our bid</Term>
              </p>
              <p className="figure-value">{fmtAmount(bid)}</p>
              {clipped && <p className="figure-note">Held at the cap</p>}
            </div>
            <div className="figure">
              <p className="figure-label">
                <Term tip={TIPS.cost}>Price actually paid</Term>
              </p>
              <p className="figure-value">{fmtAmount(e.cost)}</p>
            </div>
          </div>

          <div className="versus" role="img" aria-label={`Our bid ${fmtAmount(bid)} against price paid ${fmtAmount(e.cost)}. ${wins ? "We would win." : "We would lose."}`}>
            <div className="vs-row">
              <span className="vs-label">Our bid</span>
              <span className="vs-track">
                <span className="vs-bar vs-model" style={{ width: `${(bid / scale) * 100}%` }} />
                <span className="vs-cap" style={{ left: `${(cap / scale) * 100}%` }} hidden={cap > scale} />
              </span>
            </div>
            <div className="vs-row">
              <span className="vs-label">Price paid</span>
              <span className="vs-track">
                <span className="vs-bar vs-grey" style={{ width: `${(e.cost / scale) * 100}%` }} />
              </span>
            </div>
          </div>

          <p className={`verdict ${wins ? "is-win" : "is-lose"}`}>
            <Icon name={wins ? "check" : "alert"} size={18} />
            <span>
              {wins ? (
                <>
                  <strong>We would win this impression.</strong>{" "}
                  {e.y
                    ? "It led to a sale, so this one pays off."
                    : "It did not lead to a sale, so we would pay for nothing this time."}
                </>
              ) : (
                <>
                  <strong>We would lose this impression.</strong>{" "}
                  {e.y
                    ? "It led to a sale, so this is a missed opportunity."
                    : "It did not lead to a sale, so skipping it saves money."}
                </>
              )}
            </span>
          </p>
          <p className="footnote">
            Bid = value of a sale × chance × multiplier, kept between 0 and the{" "}
            <Term tip={TIPS.cap}>cap ({fmtAmount(cap)})</Term>. Amounts are in dataset units, not real currency.
          </p>
        </section>

        <section className="panel" aria-labelledby="why-h">
          <h2 id="why-h">Why the model thinks so</h2>
          {e.reasons.length === 0 ? (
            <p className="muted">No reasons were saved for this impression.</p>
          ) : (
            <ol className="reasons">
              {e.reasons.slice(0, 3).map((r) => {
                const { text, direction } = reasonText(r);
                return (
                  <li key={r} className={`reason reason-${direction}`}>
                    <Icon
                      name={direction === "down" ? "down" : direction === "up" ? "up" : "dot"}
                      size={18}
                      label={direction === "down" ? "Lowers the chance" : direction === "up" ? "Raises the chance" : undefined}
                    />
                    <span>{text}</span>
                  </li>
                );
              })}
            </ol>
          )}
          <p className="footnote">
            The three features that pushed this prediction hardest (SHAP values). {HIDDEN_FIELD_NOTE}
          </p>
        </section>

        <section className="panel live" aria-labelledby="live-h">
          <div className="live-head">
            <div>
              <h2 id="live-h">Ask the running service</h2>
              <p className="panel-desc">
                Sends this impression's time, campaign and sale value to <code>{API_URL}/bid</code>. The live call
                skips the hidden fields, so its chance can differ from the saved one.
              </p>
            </div>
            <button
              type="button"
              className="btn btn-primary"
              onClick={scoreLive}
              disabled={live.status === "loading"}
              aria-describedby="live-status"
            >
              <Icon name="play" size={16} />
              {live.status === "loading" ? "Scoring…" : "Score live"}
            </button>
          </div>
          <div id="live-status" aria-live="polite">
            {live.status === "idle" && <p className="muted">No live answer yet.</p>}
            {live.status === "loading" && <div className="skeleton" style={{ height: 64 }} />}
            {live.status === "error" && (
              <div className="state state-error" role="alert">
                <Icon name="alert" />
                <div>
                  {live.kind === "http" ? (
                    <>
                      <p className="state-title">The service rejected the request</p>
                      <p className="state-detail">{live.message}</p>
                    </>
                  ) : (
                    <>
                      <p className="state-title">
                        {live.kind === "timeout" ? "The service didn't answer within 5 seconds" : "The bid service isn't running"}
                      </p>
                      <p className="state-detail">
                        Couldn't reach <code>{API_URL}</code>. Start it with <code>make serve</code>, wait for{" "}
                        <code>/health</code> to answer, then try again.
                      </p>
                    </>
                  )}
                </div>
              </div>
            )}
            {live.status === "ok" && (
              <dl className="live-grid">
                <div>
                  <dt><Term tip={TIPS.chance}>Live chance</Term></dt>
                  <dd>{fmtPct(live.data.p)}</dd>
                </div>
                <div>
                  <dt><Term tip="The service's bid at its configured multiplier, already kept between its floor and cap.">Live bid</Term></dt>
                  <dd>{fmtAmount(live.data.bid)}</dd>
                </div>
                <div>
                  <dt><Term tip="Time the service spent on this request, measured inside the service.">Service time</Term></dt>
                  <dd>{live.data.latency_ms.toFixed(2)} ms</dd>
                </div>
                <div>
                  <dt><Term tip="Time from clicking the button to the answer arriving in this browser.">Round trip</Term></dt>
                  <dd>{fmtInt(Math.round(live.roundTripMs))} ms</dd>
                </div>
                <div>
                  <dt>Model version</dt>
                  <dd><code>{live.data.model_version}</code></dd>
                </div>
                <div>
                  <dt><Term tip="When the user store (Redis) is down, the service answers from a safe prior instead of failing.">Fallback used</Term></dt>
                  <dd>{live.data.fallback ? "Yes, user history was unavailable" : "No"}</dd>
                </div>
              </dl>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
