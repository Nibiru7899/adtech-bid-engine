// k6 constant-arrival-rate load test for POST /bid (open model: no coordinated omission).
// Run one RPS step per invocation:  k6 run -e RPS=200 -e DURATION=5m benchmarks/bid.js \
//     --summary-export reports/k6/rps200.json
import http from "k6/http";
import { check } from "k6";

const RPS = parseInt(__ENV.RPS || "100");
const DURATION = __ENV.DURATION || "5m";
const BASE = __ENV.BASE_URL || "http://localhost:8000";

export const options = {
  scenarios: {
    steady: {
      executor: "constant-arrival-rate",
      rate: RPS,
      timeUnit: "1s",
      duration: DURATION,
      preAllocatedVUs: Math.max(50, RPS),
      maxVUs: RPS * 5,
    },
  },
  summaryTrendStats: ["med", "p(95)", "p(99)", "p(99.9)", "max"],
  thresholds: { http_req_failed: ["rate<0.01"], http_req_duration: ["p(99)<50"] },
};

export function setup() {
  // warm-up: first requests pay for lazy imports and cold caches
  for (let i = 0; i < 200; i++) http.post(`${BASE}/bid`, body(i), headers());
}

function headers() {
  return { headers: { "Content-Type": "application/json" } };
}

function body(i) {
  return JSON.stringify({
    timestamp: 2000000 + i,
    uid: Math.floor(Math.random() * 1000000),
    campaign: Math.floor(Math.random() * 600),
    time_since_last_click: -1,
    cat1: i % 9, cat2: i % 70, cat3: i % 1800, cat4: i % 21, cat5: i % 51,
    cat6: i % 30, cat7: i % 5000, cat8: i % 11, cat9: i % 30,
    cpo: 0.5,
  });
}

export default function () {
  const res = http.post(`${BASE}/bid`, body(__ITER), headers());
  check(res, {
    "status 200": (r) => r.status === 200,
    "bid within bounds": (r) => {
      const b = r.json("bid");
      return b >= 0 && b <= 0.05;
    },
  });
}
