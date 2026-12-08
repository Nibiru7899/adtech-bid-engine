"""Generate a 2k-row synthetic fixture with the real Criteo attribution schema (seeded)."""

from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_events.csv"


def main(n: int = 2000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(0, 30 * 86400, n))
    campaign = rng.integers(0, 20, n)
    p = 0.02 * (1 + campaign / 20)
    conv = rng.random(n) < p
    delay = rng.exponential(2 * 86400, n).astype(int)
    attr = conv & (rng.random(n) < 0.7)
    click = rng.random(n) < 0.05
    df = pl.DataFrame(
        {
            "timestamp": ts,
            "uid": rng.integers(0, 600, n),
            "campaign": campaign,
            "conversion": conv.astype(int),
            "conversion_timestamp": np.where(conv, ts + delay, -1),
            "conversion_id": np.where(conv, rng.integers(0, 10**6, n), -1),
            "attribution": attr.astype(int),
            "click": click.astype(int),
            "click_pos": np.where(conv, rng.integers(0, 3, n), -1),
            "click_nb": np.where(conv, rng.integers(0, 5, n), -1),
            "cost": rng.gamma(2.0, 0.0008, n).round(6),
            "cpo": np.where(attr, 0.8, 0.0),
            "time_since_last_click": np.where(rng.random(n) < 0.8, -1, rng.integers(0, 10**6, n)),
            **{f"cat{i}": rng.integers(0, 50 * i, n) for i in range(1, 10)},
        }
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(OUT)
    print(f"wrote {OUT} shape={df.shape} positives={int(df['attribution'].sum())}")


if __name__ == "__main__":
    main()
