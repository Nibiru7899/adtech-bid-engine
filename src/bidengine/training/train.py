"""`make train`: LightGBM variants + calibrator bake-off, logged to MLflow.

Variants (CONTEXT §7): `champion` (oracle, label=attribution), `conv` (E1, label=conversion),
`prod` (E2, production-realistic window and labels visible at deployment).
Early stopping uses cal day `es_day`; calibrators use `calib_days`. TEST IS NOT READ.
Heavy: run in the background.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import structlog

from bidengine import metrics as m
from bidengine.config import ROOT, load_model, load_split
from bidengine.training import calibration, lgbm, tables

log = structlog.get_logger()
CALIB_ORDER = ["none", "temperature", "platt", "isotonic"]  # simplest first; wins ties


@dataclass(frozen=True)
class Variant:
    name: str
    label_col: str
    train: tuple[int, int]
    label_cutoff_day: int | None = None


def variants() -> list[Variant]:
    s = load_split()
    return [
        Variant("champion", "y_attr_w", s.oracle.train),
        Variant("conv", "y_conv_w", s.oracle.train),
        Variant(
            "prod",
            "y_attr_w",
            s.production_realistic.train,
            s.production_realistic.label_cutoff_day,
        ),
    ]


def choose_calibrator(
    p_a: np.ndarray[Any, Any],
    y_a: np.ndarray[Any, Any],
    p_b: np.ndarray[Any, Any],
    y_b: np.ndarray[Any, Any],
    base: float,
    tol: float = 1e-4,
) -> tuple[str, dict[str, dict[str, float]]]:
    """Two-fold swap on the calibration days: fit on A score on B and vice versa. Pick the
    lowest mean NE, preferring the simpler method unless another beats it by more than `tol`."""
    table: dict[str, dict[str, float]] = {}
    for name in CALIB_ORDER:
        nes, eces = [], []
        for pf, yf, pe, ye in ((p_a, y_a, p_b, y_b), (p_b, y_b, p_a, y_a)):
            q = calibration.CALIBRATORS[name]().fit(pf, yf).predict(pe)
            nes.append(m.normalized_entropy(ye, q, base))
            eces.append(m.ece_equal_mass(ye, q))
        table[name] = {"ne": float(np.mean(nes)), "ece": float(np.mean(eces))}
    best = CALIB_ORDER[0]
    for name in CALIB_ORDER[1:]:
        if table[name]["ne"] < table[best]["ne"] - tol:
            best = name
    return best, table


def train_variant(v: Variant) -> dict[str, Any]:
    cfg, split = load_model(), load_split()
    seed0_summary: dict[str, Any] = {}
    cols = ["timestamp", "day", "y_attr_w", "y_conv_w", "conversion_timestamp", "cost", "cpo"]
    from bidengine.features.library import FEATURE_NAMES

    cols = [*cols, *FEATURE_NAMES]
    if v.label_cutoff_day is None:
        tr = tables.window(*v.train, cols, sample=cfg.train_subsample_rows, seed=0)
        es = tables.window(cfg.es_day, cfg.es_day, cols)
        y_tr, y_es = tr[v.label_col].to_numpy(), es[v.label_col].to_numpy()
    else:
        # Production-realistic: labels visible at deployment only. Cal days are not labelled yet,
        # so early stopping uses the LAST TRAIN DAY (held out of fitting) with observed labels.
        tr = tables.window(v.train[0], v.train[1] - 1, cols, sample=cfg.train_subsample_rows)
        es = tables.window(v.train[1], v.train[1], cols)
        y_tr = tables.observed_label(tr, v.label_cutoff_day)
        y_es = tables.observed_label(es, v.label_cutoff_day)
    x_tr, x_es = tables.xmat(tr), tables.xmat(es)
    base = float(y_tr.mean())
    out_dir = tables.MODELS / v.name
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_lo, cal_hi = cfg.calib_days
    ca = tables.window(cal_lo, cal_lo, cols)
    cb = tables.window(cal_hi, cal_hi, cols)
    ya, yb = ca[v.label_col].to_numpy(), cb[v.label_col].to_numpy()
    xa, xb = tables.xmat(ca), tables.xmat(cb)

    per_seed: list[dict[str, float]] = []
    for seed in cfg.seeds:
        booster = lgbm.fit_booster(x_tr, y_tr, x_es, y_es, cfg, seed)
        booster.save_model(str(out_dir / f"lgbm_seed{seed}.txt"))
        p = lgbm.predict(booster, xb)
        per_seed.append(
            {
                "seed": float(seed),
                "best_iter": float(booster.best_iteration),
                "cal_ne": m.normalized_entropy(yb, p, base),
                "cal_ece": m.ece_equal_mass(yb, p),
            }
        )
        log.info("trained", variant=v.name, **per_seed[-1])
        if seed == cfg.seeds[0]:
            pa_, pb_ = lgbm.predict(booster, xa), p
            best, table = choose_calibrator(pa_, ya, pb_, yb, base)
            final = calibration.CALIBRATORS[best]().fit(
                np.concatenate([pa_, pb_]), np.concatenate([ya, yb])
            )
            joblib.dump(final, out_dir / "calibrator.joblib")
            seed0_summary = {"calibrator": best, "calibrator_table": table}

    meta = {
        "variant": v.name,
        "label": v.label_col,
        "train_days": list(v.train),
        "train_rows": int(len(y_tr)),
        "train_base_rate": base,
        "champion_seed": cfg.seeds[0],
        "features": FEATURE_NAMES,
        "per_seed": per_seed,
        **seed0_summary,
        **tables.lineage(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    _split_check(split.oracle.cal, cfg.es_day, cfg.calib_days)
    return meta


def _split_check(cal: tuple[int, int], es_day: int, calib: tuple[int, int]) -> None:
    assert cal[0] <= es_day < calib[0] <= calib[1] <= cal[1], "es/calib days must be inside cal"


def log_mlflow(metas: list[dict[str, Any]]) -> None:
    """Best-effort MLflow logging + `champion` alias. Skipped quietly if mlflow is unavailable."""
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping logging")
        return
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT.as_posix()}/mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("bidengine")
    for meta in metas:
        with mlflow.start_run(run_name=meta["variant"]) as run:
            mlflow.log_params(
                {k: meta[k] for k in ("variant", "label", "train_rows", "calibrator") if k in meta}
            )
            mlflow.set_tags({k: meta[k] for k in ("git_sha", "data_sha", "config_hash")})
            for row in meta["per_seed"]:
                mlflow.log_metric("cal_ne", row["cal_ne"], step=int(row["seed"]))
            mlflow.log_artifacts(str(tables.MODELS / meta["variant"]))
            if meta["variant"] == "champion":
                _register_champion(mlflow, run.info.run_id)


def _register_champion(mlflow: Any, run_id: str) -> None:
    """Register the run's artifacts as a model version and point the `champion` alias at it.
    Best effort: the service loads files from models/champion, so a failure is not fatal."""
    try:
        client = mlflow.tracking.MlflowClient()
        name = "bidengine-champion"
        try:
            client.create_registered_model(name)
        except Exception:  # already exists
            pass
        mv = client.create_model_version(name, source=f"runs:/{run_id}/", run_id=run_id)
        client.set_registered_model_alias(name, "champion", mv.version)
    except Exception as e:
        log.warning("mlflow registry step skipped", error=repr(e))


def main(only: list[str] | None = None) -> None:
    metas = []
    for v in variants():
        if only is None or v.name in only:
            metas.append(train_variant(v))
        else:  # reuse the saved result so MLflow still logs every variant
            metas.append(json.loads((tables.MODELS / v.name / "meta.json").read_text()))
    log_mlflow(metas)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or None)
