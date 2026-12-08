import numpy as np

from bidengine.features.library import FEATURE_NAMES
from bidengine.training.explain import top_reasons


def test_top_reasons_orders_by_strength_and_direction() -> None:
    c = np.zeros(len(FEATURE_NAMES))
    c[FEATURE_NAMES.index("f_camp_rate_asof")] = 0.9
    c[FEATURE_NAMES.index("f_user_first_seen")] = -0.5
    c[FEATURE_NAMES.index("f_user_n_imps")] = 0.1
    r = top_reasons(c, k=3)
    assert [x["feature"] for x in r] == ["f_camp_rate_asof", "f_user_first_seen", "f_user_n_imps"]
    assert r[0]["direction"] == "up" and r[1]["direction"] == "down"
    assert "brand-new" in r[1]["text"]
