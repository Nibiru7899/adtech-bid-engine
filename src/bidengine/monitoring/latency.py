"""Build reports/latency.md from k6 `--summary-export` JSON files (one per RPS step)."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

from bidengine.config import ROOT

K6_DIR = ROOT / "reports" / "k6"


def parse(d: dict[str, Any]) -> dict[str, float]:
    """Pull the numbers we report out of one k6 summary-export JSON."""
    m = d["metrics"]
    lat = m["http_req_duration"]
    return {
        "rps": float(m["http_reqs"]["rate"]),
        "p50": float(lat["med"]),
        "p95": float(lat["p(95)"]),
        "p99": float(lat["p(99)"]),
        "p999": float(lat.get("p(99.9)", float("nan"))),
        "errors": float(m.get("http_req_failed", {}).get("value", 0.0)),
    }


def row(step: str, d: dict[str, Any]) -> str:
    r = parse(d)
    return (
        f"| {step} | {r['rps']:.0f} | {r['p50']:.2f} | {r['p95']:.2f} | "
        f"{r['p99']:.2f} | {r['p999']:.2f} | {r['errors'] * 100:.2f}% |"
    )


def build(k6_dir: Path = K6_DIR, out: Path = ROOT / "reports" / "latency.md") -> str:
    files = sorted(k6_dir.glob("*.json"))
    lines = [
        "# Latency (k6 constant-arrival-rate, client-side, milliseconds)",
        "",
        f"Hardware: {platform.processor() or platform.machine()}, {platform.platform()}. "
        "API in Docker Compose with Redis; see docker-compose.yml for worker count. Warm-up "
        "excluded; each step ran at a fixed arrival rate (open model, no coordinated omission).",
        "",
        "| step | achieved RPS | p50 | p95 | p99 | p99.9 | errors |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [row(f.stem, json.loads(f.read_text())) for f in files]
    if not files:
        lines.append("| (no k6 results yet: run `make loadtest`) | | | | | | |")
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    build()
