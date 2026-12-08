"""TSV -> time-sorted Parquet with a `day` column, via DuckDB (never Pandas)."""

import hashlib
import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "criteo" / "criteo_attribution_dataset.tsv.gz"
OUT = ROOT / "data" / "processed" / "events.parquet"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(src: Path = RAW, out: Path = OUT, delim: str = "\t") -> dict[str, object]:
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(
        f"""COPY (
              SELECT *, CAST(timestamp // 86400 AS INTEGER) AS day
              FROM read_csv('{src.as_posix()}', delim='{delim}', header=true, sample_size=100000)
              ORDER BY timestamp
            ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"""
    )
    rows = con.execute(f"SELECT count(*) FROM read_parquet('{out.as_posix()}')").fetchone()
    manifest = {"source": src.name, "source_sha256": sha256(src), "rows": rows[0] if rows else 0}
    (out.parent / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    if not RAW.exists():
        sys.exit(f"missing {RAW}; run `make data` (see docs/PROGRESS.md)")
    print(convert())
