# ADR-0001: DuckDB + Parquet for data prep

**Status:** accepted.

**Context.** The 2.4 GB TSV (16.47M rows) must not be loaded into Pandas on a 24 GB laptop.

**Decision.** Read the gz TSV with DuckDB, write a time-sorted Parquet (events.parquet, 372 MB measured), query with DuckDB/Polars lazily.

**Consequences.** Fast scans and SQL audits, bounded memory (memory_limit 8GB). Rejected: Pandas read_csv (memory), Postgres (unnecessary).
