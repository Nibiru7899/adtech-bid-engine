"""Optional deep challengers (CONTEXT §7): E4 DCN-V2 and E5 ESMM-style multi-task, in PyTorch.

Install first: `uv sync --extra deep` (torch is large; AGENTS §9 says ask before installing).
Same features, same oracle split, same early-stopping day as LightGBM. Categorical features are
the dense vocab codes from features.library (shifted by +1 so -1 'unknown' becomes index 0);
numeric features are standardised with train-window statistics. Runs on the GPU with fp16 autocast
when CUDA is available, otherwise CPU. Scores are reported on test against the LightGBM champion
with the same paired-by-day bootstrap; nothing here replaces the champion automatically.

`python -m bidengine.training.deep [dcn|esmm|all]` -> reports/deep.md
"""

from __future__ import annotations

import functools
import sys
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray

from bidengine import metrics as m
from bidengine.config import load_model, load_split
from bidengine.features.library import CATEGORICAL, FEATURE_NAMES
from bidengine.training import lgbm, tables

log = structlog.get_logger()
F = NDArray[np.float64]
NUMERIC = [n for n in FEATURE_NAMES if n not in CATEGORICAL]
SAMPLE = 4_000_000
BATCH = 8192
EPOCHS = 4
EMB_DIM = 16


def _arrays(lo: int, hi: int, sample: int | None = None) -> dict[str, Any]:
    cols = ["day", "y_attr_w", "y_conv_w", *FEATURE_NAMES]
    df = tables.window(lo, hi, cols, sample=sample)
    cat = np.stack([df[c].to_numpy() for c in CATEGORICAL], axis=1).astype(np.int64) + 1
    num = np.stack([df[c].to_numpy() for c in NUMERIC], axis=1).astype(np.float32)
    return {
        "cat": np.clip(cat, 0, None),
        "num": num,
        "y": df["y_attr_w"].to_numpy().astype(np.float32),
        "y_conv": df["y_conv_w"].to_numpy().astype(np.float32),
        "day": df["day"].to_numpy().astype(np.float64),
        "x_lgbm": tables.xmat(df),
    }


def _build(kind: str, cardinalities: list[int], n_num: int) -> Any:
    import torch
    from torch import nn

    class Embeddings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tables = nn.ModuleList(nn.Embedding(c + 1, EMB_DIM) for c in cardinalities)

        def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
            embs = [t(cat[:, i]) for i, t in enumerate(self.tables)]
            return torch.cat([*embs, num], dim=1)

    d_in = EMB_DIM * len(cardinalities) + n_num

    class CrossV2(nn.Module):
        """DCN-V2 cross layer: x_{l+1} = x0 * (W x_l + b) + x_l (full-rank W)."""

        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(d_in, d_in)

        def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = x0 * self.lin(x) + x
            return out

    def mlp(width: int = 256) -> nn.Module:
        return nn.Sequential(
            nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(0.1), nn.Linear(width, 128), nn.ReLU()
        )

    class DCNV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = Embeddings()
            self.cross = nn.ModuleList(CrossV2() for _ in range(3))
            self.deep = mlp()
            self.head = nn.Linear(d_in + 128, 1)

        def forward(self, cat: torch.Tensor, num: torch.Tensor) -> dict[str, torch.Tensor]:
            x0 = self.emb(cat, num)
            x = x0
            for layer in self.cross:
                x = layer(x0, x)
            logit = self.head(torch.cat([x, self.deep(x0)], dim=1)).squeeze(1)
            return {"attr": logit}

    class ESMM(nn.Module):
        """Shared embeddings, two towers. p(attr) = p(conv) * p(attr | conv), trained on both
        labels, so sparse attributed positives borrow strength from the denser conversion label."""

        def __init__(self) -> None:
            super().__init__()
            self.emb = Embeddings()
            self.conv_tower, self.attr_tower = mlp(), mlp()
            self.conv_head, self.attr_head = nn.Linear(128, 1), nn.Linear(128, 1)

        def forward(self, cat: torch.Tensor, num: torch.Tensor) -> dict[str, torch.Tensor]:
            x = self.emb(cat, num)
            p_conv = torch.sigmoid(self.conv_head(self.conv_tower(x)).squeeze(1))
            p_attr_given = torch.sigmoid(self.attr_head(self.attr_tower(x)).squeeze(1))
            p_attr = (p_conv * p_attr_given).clamp(1e-7, 1 - 1e-7)
            return {"attr": torch.logit(p_attr), "conv": torch.logit(p_conv.clamp(1e-7, 1 - 1e-7))}

    return DCNV2() if kind == "dcn" else ESMM()


def train_deep(kind: str, seed: int = 0) -> dict[str, Any]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg, s = load_model(), load_split().oracle
    tr = _arrays(*s.train, sample=SAMPLE)
    es = _arrays(cfg.es_day, cfg.es_day)
    te = _arrays(*s.test)
    mu, sd = tr["num"].mean(0), tr["num"].std(0) + 1e-6
    for d in (tr, es, te):
        d["num"] = (d["num"] - mu) / sd
    cards = [int(max(tr["cat"][:, i].max(), es["cat"][:, i].max(), te["cat"][:, i].max())) + 1
             for i in range(len(CATEGORICAL))]  # fmt: skip
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build(kind, cards, len(NUMERIC)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    def tensors(d: dict[str, Any], idx: Any) -> tuple[Any, ...]:
        return tuple(torch.from_numpy(d[k][idx]).to(dev) for k in ("cat", "num", "y", "y_conv"))

    def predict(d: dict[str, Any]) -> F:
        model.eval()
        outs = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            for i in range(0, len(d["y"]), BATCH * 4):
                sl = slice(i, i + BATCH * 4)
                c, n = (torch.from_numpy(d[k][sl]).to(dev) for k in ("cat", "num"))
                outs.append(torch.sigmoid(model(c, n)["attr"].float()).cpu().numpy())
        model.train()
        return np.concatenate(outs).astype(np.float64)

    base = float(tr["y"].mean())
    best, best_state, bad = np.inf, None, 0
    for epoch in range(EPOCHS):
        perm = np.random.permutation(len(tr["y"]))
        for i in range(0, len(perm), BATCH):
            c, n, y, yc = tensors(tr, perm[i : i + BATCH])
            with torch.autocast(dev, enabled=dev == "cuda"):
                out = model(c, n)
                loss = bce(out["attr"].float(), y)
                if "conv" in out:
                    loss = loss + bce(out["conv"].float(), yc)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        ne = m.normalized_entropy(es["y"].astype(np.float64), predict(es), base)
        log.info("deep epoch", kind=kind, epoch=epoch, es_ne=ne)
        if ne < best:
            best, best_state, bad = ne, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 1:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    p_te = predict(te)
    return {"kind": kind, "p_test": p_te, "test": te, "base": base, "es_ne": best, "device": dev}


def _ne(y: F, p: F, base: float) -> float:
    return m.normalized_entropy(y, p, base)


def compare(results: list[dict[str, Any]]) -> list[str]:
    from bidengine.training.evaluate import load_variant

    boosters, cal, meta = load_variant("champion")
    lines = ["# Deep challengers (E4 DCN-V2, E5 ESMM)", "", f"Lineage: {tables.lineage()}", ""]
    for r in results:
        te = r["test"]
        y = te["y"].astype(np.float64)
        p_lgb = cal.predict(lgbm.predict(boosters[0], te["x_lgbm"]))
        base = float(meta["train_base_rate"])
        ne = m.normalized_entropy(y, r["p_test"], base)
        d = m.paired_bootstrap_delta(
            functools.partial(_ne, base=base), y, r["p_test"], p_lgb, te["day"]
        )
        lines += [
            f"## {'E4 DCN-V2' if r['kind'] == 'dcn' else 'E5 ESMM'} ({r['device']})",
            "",
            f"Test NE {ne:.5f} (LightGBM champion {m.normalized_entropy(y, p_lgb, base):.5f}); "
            f"ECE {m.ece_equal_mass(y, r['p_test']):.5f}; Σp/Σy {m.calibration_ratio(y, r['p_test']):.3f}.",
            f"ΔNE (deep − LightGBM) = {d[0]:+.5f} [{d[1]:+.5f}, {d[2]:+.5f}] (paired over test days; "
            "negative with a range excluding 0 = deep wins; otherwise 'GBDT wins' is the finding).",
            "",
        ]
    return lines


def main(which: str = "all") -> None:
    kinds = ["dcn", "esmm"] if which == "all" else [which]
    results = [train_deep(k) for k in kinds]
    (tables.REPORTS / "deep.md").write_text("\n".join(compare(results)) + "\n", encoding="utf-8")
    log.info("deep done")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
