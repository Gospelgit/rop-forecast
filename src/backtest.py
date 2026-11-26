"""Rolling-depth backtest for ROP prediction (FORGE 58-32).

At each origin depth we train only on footage drilled above it, predict the next
BLOCK_FT of hole, score, then move the origin down by BLOCK_FT. No later data is
ever used for training.

Each physics model is fitted two ways:
  <name>_all     on all footage above the origin
  <name>_recent  on the last WINDOW_FT above the origin only (adapts to the current rock)
"""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import OTHER, PHYSICS
from load_forge import CLEAN, load_clean
from ml_models import ML, add_context

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

FIRST_ORIGIN_FT = 1000
BLOCK_FT = 500
WINDOW_FT = 300


def windowed(fn, train, test):
    return fn(train[train.depth_ft > train.depth_ft.max() - WINDOW_FT], test)


MODELS = dict(OTHER)
for name, fn in PHYSICS.items():
    MODELS[f"{name}_all"] = fn
    MODELS[f"{name}_recent"] = partial(windowed, fn)
MODELS.update(ML)


def score(y, p) -> dict:
    return {"mae_fph": float(np.mean(np.abs(y - p))),
            "mdape_pct": float(np.median(np.abs(y - p) / y) * 100)}


def run(df: pd.DataFrame) -> pd.DataFrame:
    df = add_context(df)  # context per row uses only footage above its block boundary
    rows, origin = [], FIRST_ORIGIN_FT
    while origin < df.depth_ft.max():
        train = df[df.depth_ft <= origin]
        test = df[(df.depth_ft > origin) & (df.depth_ft <= origin + BLOCK_FT)]
        if len(test) > 50:
            y = test.rop_fph.to_numpy()
            for name, fn in MODELS.items():
                rows.append({"origin_ft": origin, "model": name, "n_test": len(test),
                             **score(y, fn(train, test))})
        origin += BLOCK_FT
    return pd.DataFrame(rows)


def summary(res: pd.DataFrame) -> pd.DataFrame:
    best = res.loc[res.groupby("origin_ft").mdape_pct.idxmin(), "model"].value_counts()
    out = res.groupby("model").agg(mae_fph=("mae_fph", "mean"), mdape_pct=("mdape_pct", "mean"),
                                   worst_block_pct=("mdape_pct", "max"))
    out["blocks_won"] = best.reindex(out.index).fillna(0).astype(int)
    return out.sort_values("mdape_pct").round(1)


if __name__ == "__main__":
    df = pd.read_csv(CLEAN) if CLEAN.exists() else load_clean()[0]
    res = run(df)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "backtest_all_models.csv", index=False)
    s = summary(res)
    s.to_csv(RESULTS / "model_summary.csv")
    print(s.to_string())
