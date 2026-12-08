"""Replace the synthetic fixture with a real 50k-row contiguous slice (committed, <= 50k rows).

Needs data/processed/events.parquet (make data). Takes the rows starting at the beginning of day
10, so user history and campaign stats look like real traffic. Light: one DuckDB query.
"""

from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "real_slice.csv"


def main(n: int = 50_000, start_day: int = 10) -> None:
    con = duckdb.connect()
    src = (ROOT / "data" / "processed" / "events.parquet").as_posix()
    con.execute(
        f"""COPY (SELECT * EXCLUDE (day) FROM read_parquet('{src}')
                  WHERE day >= {start_day} ORDER BY timestamp LIMIT {n})
            TO '{OUT.as_posix()}' (HEADER, DELIMITER ',')"""
    )
    rows = con.execute(f"SELECT count(*) FROM read_csv('{OUT.as_posix()}')").fetchone()
    print(f"wrote {OUT} rows={rows[0] if rows else 0}")


if __name__ == "__main__":
    main()
