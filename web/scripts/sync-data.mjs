// Copies the evaluation reports the UI reads into web/public/data/ so the app works as a
// static site. Runs before `dev` and `build`. Read-only on ../reports; never invents numbers.
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const reports = resolve(here, "..", "..", "reports");
const out = resolve(here, "..", "public", "data");
mkdirSync(out, { recursive: true });

const missing = [];

function copyJson(src, dest) {
  const p = join(reports, src);
  if (!existsSync(p)) {
    missing.push(src);
    return;
  }
  const parsed = JSON.parse(readFileSync(p, "utf8"));
  writeFileSync(join(out, dest), JSON.stringify(parsed));
}

/** Minimal RFC-4180 CSV parser (handles quoted fields, embedded commas and quotes). */
function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") {
      row.push(field);
      field = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else field += c;
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

function convertExamples() {
  const p = join(reports, "ui_examples.csv");
  if (!existsSync(p)) {
    missing.push("ui_examples.csv");
    return;
  }
  const [header, ...body] = parseCsv(readFileSync(p, "utf8"));
  const examples = body.map((cells, idx) => {
    const rec = { id: idx };
    const features = {};
    header.forEach((h, k) => {
      const v = cells[k] ?? "";
      if (h === "reasons") rec.reasons = v ? v.split(" | ").map((s) => s.trim()) : [];
      else if (h.startsWith("x_")) features[h.slice(2)] = Number(v);
      else rec[h] = Number(v);
    });
    rec.features = features;
    return rec;
  });
  writeFileSync(join(out, "examples.json"), JSON.stringify(examples));
}

copyJson("summary.json", "summary.json");
convertExamples();
const steps = [];
for (const name of ["rps100", "rps200", "rps400"]) {
  const p = join(reports, "k6", `${name}.json`);
  if (!existsSync(p)) {
    missing.push(`k6/${name}.json`);
    continue;
  }
  const m = JSON.parse(readFileSync(p, "utf8")).metrics ?? {};
  const d = m.http_req_duration ?? {};
  steps.push({
    step: name,
    target_rps: Number(name.replace("rps", "")),
    achieved_rps: m.http_reqs?.rate ?? null,
    requests: m.http_reqs?.count ?? null,
    p50: d.med ?? null,
    p95: d["p(95)"] ?? null,
    p99: d["p(99)"] ?? null,
    p999: d["p(99.9)"] ?? null,
    max: d.max ?? null,
    error_rate: m.http_req_failed?.value ?? null,
  });
}
let hardware = null;
const latencyMd = join(reports, "latency.md");
if (existsSync(latencyMd)) {
  const hw = readFileSync(latencyMd, "utf8").match(/^Hardware:\s*(.+)$/m);
  // keep only the machine description; the rest of that line describes the setup
  hardware = hw ? hw[1].split(". API")[0].trim() : null;
}
writeFileSync(join(out, "latency.json"), JSON.stringify({ hardware, steps }));

// Headline model table from reports/metrics.md (first markdown table). Values are copied verbatim.
const metricsPath = join(reports, "metrics.md");
if (existsSync(metricsPath)) {
  const lines = readFileSync(metricsPath, "utf8").split(/\r?\n/);
  const start = lines.findIndex((l) => /^\|\s*model\s*\|/.test(l));
  const models = [];
  if (start >= 0) {
    const cols = lines[start].split("|").slice(1, -1).map((s) => s.trim());
    for (let i = start + 2; i < lines.length && lines[i].startsWith("|"); i++) {
      const cells = lines[i].split("|").slice(1, -1).map((s) => s.trim());
      const rec = { model: cells[0] };
      cols.slice(1).forEach((c, k) => {
        const m = cells[k + 1].match(/^(-?[\d.]+)(?:\s*\[(-?[\d.]+),\s*(-?[\d.]+)\])?/);
        rec[c] = m ? { v: Number(m[1]), lo: m[2] ? Number(m[2]) : null, hi: m[3] ? Number(m[3]) : null } : null;
      });
      models.push(rec);
    }
  }
  writeFileSync(join(out, "metrics.json"), JSON.stringify(models));
} else missing.push("metrics.md");

if (missing.length) {
  console.warn(`[sync-data] missing in reports/: ${missing.join(", ")} (the UI shows an error state)`);
} else {
  console.log(`[sync-data] wrote summary.json, examples.json, latency.json to ${out}`);
}
