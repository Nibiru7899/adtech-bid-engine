import json
import math
from pathlib import Path

from bidengine.ui import data as d


def test_formatters() -> None:
    assert d.fmt_pct(0.0123) == "1.23%"
    assert d.fmt_int(1234567.4) == "1,234,567"
    assert d.fmt_amount(0.000158) == "0.000158 units"
    assert d.fmt_units(1234.56) == "1,234.6 units"


def test_step_label() -> None:
    assert d.step_label("rps1000") == "1,000 requests/s"
    assert d.step_label("warmup") == "warmup"


def test_empty_states_return_none(tmp_path: Path) -> None:
    assert d.load_summary(tmp_path / "nope.json") is None
    assert d.load_examples(tmp_path / "nope.csv") is None
    assert d.load_latency(tmp_path) == []


def test_whatif_bid_is_clipped() -> None:
    assert d.whatif_bid(0.5, 100.0, 1.0, 0.0, 5.0) == 5.0
    assert d.whatif_bid(float("nan"), 1.0, 1.0, 0.1, 5.0) == 0.1


def test_money_rows_sorted_and_labelled(tmp_path: Path) -> None:
    s = {"money": [
        {"policy": "champion s=1.0", "roi": 0.5, "wins": 1, "spend": 1.0, "profit": 0.5},
        {"policy": "champion s=0.5", "roi": 0.9, "wins": 1, "spend": 1.0, "profit": 0.9},
        {"policy": "bid the logged cost", "roi": 0.1, "wins": 2, "spend": 2.0, "profit": 0.2},
    ]}  # fmt: skip
    rows = d.money_rows(s)
    assert [r["label"] for r in rows] == ["Our model", "Bid exactly what was paid"]
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    assert d.load_summary(p) == s


def test_money_rows_drop_identical_uncalibrated() -> None:
    champ = {"policy": "champion s=1.0", "roi": 0.5, "wins": 1, "spend": 1.0, "profit": 0.5}
    same = {**champ, "policy": "uncalibrated s=1.0"}
    other = {**champ, "policy": "uncalibrated s=1.0", "roi": 0.4, "profit": 0.4}
    assert [r["label"] for r in d.money_rows({"money": [champ, same]})] == ["Our model"]
    labels = [r["label"] for r in d.money_rows({"money": [champ, other]})]
    assert labels == ["Our model", "Same model, no calibration"]


def _pts(pred: list[float], obs: list[float], lo: float = 0.0) -> dict[str, list[float]]:
    return {"pred": pred, "obs": obs, "lo": [lo] * len(pred), "hi": [1.0] * len(pred)}


def test_calibration_identity_ignores_bands() -> None:
    a, b = _pts([0.1, 0.2], [0.1, 0.3]), _pts([0.1, 0.2], [0.1, 0.3], lo=0.05)
    assert d.calibration_is_identity({"reliability": {d.UNCALIBRATED: a, d.CHAMPION: b}})
    c = _pts([0.1, 0.2], [0.2, 0.3])
    assert not d.calibration_is_identity({"reliability": {d.UNCALIBRATED: c, d.CHAMPION: b}})
    assert not d.calibration_is_identity({"reliability": {d.CHAMPION: b}})


def test_calibration_stats_hand_computed() -> None:
    st = d.calibration_stats(_pts([0.1, 0.3], [0.2, 0.2]))
    assert math.isclose(st["gap"], 0.1)  # (|0.1-0.2| + |0.3-0.2|) / 2
    assert math.isclose(st["ratio"], 1.0)  # 0.4 / 0.4
    assert math.isnan(d.calibration_stats(_pts([], []))["gap"])


def test_reliability_table_rows() -> None:
    rows = d.reliability_table(_pts([0.1, 0.3], [0.2, 0.2]))
    assert rows[1] == {
        "Bin": 2, "Model said": 0.3, "Really converted": 0.2, "Range low": 0.0, "Range high": 1.0
    }  # fmt: skip


def test_eu_rows_dedupe() -> None:
    eu = {"champion s=1.0": {"0.5": 2.0}, "uncalibrated s=1.0": {"0.5": 2.0},
          "bid the logged cost": {"0.5": 1.0}}  # fmt: skip
    rows = d.eu_rows({"eu": eu})
    assert [r["Strategy"] for r in rows] == ["Our model", "Bid exactly what was paid"]
    assert rows[0]["σ = 0.5"] == 2.0
