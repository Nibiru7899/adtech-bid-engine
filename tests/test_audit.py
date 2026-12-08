from pathlib import Path

from bidengine.data import audit, to_parquet

FIX = Path(__file__).parent / "fixtures" / "synthetic_events.csv"


def test_pipeline_on_fixture(tmp_path: Path) -> None:
    out = tmp_path / "events.parquet"
    m = to_parquet.convert(FIX, out, delim=",")
    assert m["rows"] == 2000
    rep = tmp_path / "audit.md"
    audit.run(out, rep)
    text = rep.read_text(encoding="utf-8")
    assert "Conversion delay CDF" in text and "TODO" not in text
