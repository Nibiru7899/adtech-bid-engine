"""Day-window helpers driven by configs/split.yaml. Splits are by time only, never random."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bidengine.config import SplitConfig, Window

Part = Literal["train", "cal", "test"]


def day_mask(day: NDArray[np.int_], window: tuple[int, int]) -> NDArray[np.bool_]:
    return (day >= window[0]) & (day <= window[1])


def masks(day: NDArray[np.int_], w: Window) -> dict[Part, NDArray[np.bool_]]:
    m: dict[Part, NDArray[np.bool_]] = {
        "train": day_mask(day, w.train),
        "cal": day_mask(day, w.cal),
        "test": day_mask(day, w.test),
    }
    return m


def assert_disjoint_and_ordered(cfg: SplitConfig) -> None:
    for w in (cfg.oracle, cfg.production_realistic):
        assert w.train[1] < w.cal[0] <= w.cal[1] < w.test[0] <= w.test[1] <= cfg.last_mature_day
