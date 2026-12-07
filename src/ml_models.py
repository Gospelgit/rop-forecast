"""Machine-learning ROP models for the rolling backtest.

ml_raw     gradient boosting on the raw drilling parameters only
           (WOB, RPM, torque, pump pressure, flow). Target: ln ROP.
ml_hybrid  gradient boosting that also sees what the physics knew at the start of
           the block: recent ROP, recent Teale energy, and the Teale and
           Bourgoyne-Young predictions. Target: ln(ROP / recent ROP), i.e. how
           much faster or slower than the last 100 ft.

Leakage control: every row gets its context from the block boundary above it
(multiples of BLOCK_FT), using only footage above that boundary. Test rows are
treated exactly the same way, so training and testing see the same kind of
information.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from baselines import LOOKBACK_FT, bourgoyne

BLOCK_FT = 500
WINDOW_FT = 300
RAW = ["wob_klb", "rpm", "torque_psi", "spp_psi", "flow_gpm"]
CONTEXT = ["rop_recent", "energy_recent", "teale_pred", "bourgoyne_pred", "ft_into_block"]


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    """Context features for every row, computed from footage above its block boundary."""
    out = []
    df = df.assign(block=(df.depth_ft // BLOCK_FT * BLOCK_FT).astype(int))
    for b, rows in df.groupby("block"):
        above = df[df.depth_ft <= b]
        if len(above) < 100:
            continue
        recent = above[above.depth_ft > b - LOOKBACK_FT]
        window = above[above.depth_ft > b - WINDOW_FT]
        if len(recent) < 20 or len(window) < 50:
            continue
        rop_recent = recent.rop_fph.median()
        energy = np.median(recent.rpm * recent.torque_psi / recent.rop_fph)
        out.append(rows.assign(
            rop_recent=rop_recent,
            energy_recent=energy,
            teale_pred=rows.rpm * rows.torque_psi / energy,
            bourgoyne_pred=bourgoyne(window, rows),
            ft_into_block=rows.depth_ft - b,
        ))
    return pd.concat(out).sort_values("depth_ft")


def _gbm():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def ml_raw(train, test):
    m = _gbm().fit(train[RAW], np.log(train.rop_fph))
    return np.exp(m.predict(test[RAW]))


def ml_hybrid(train, test):
    feats = RAW + CONTEXT
    y = np.log(train.rop_fph / train.rop_recent)
    m = _gbm().fit(train[feats], y)
    return test.rop_recent.to_numpy() * np.exp(m.predict(test[feats]))


def _recent_only(fn, ft):
    def wrapped(train, test):
        return fn(train[train.depth_ft > train.depth_ft.max() - ft], test)
    return wrapped


# Recent-window versions. Both windows were fixed before running: 300 ft matches the
# physics models; 1,000 ft gives the trees roughly three times more rows.
ML = {"ml_raw": ml_raw, "ml_hybrid": ml_hybrid}
for ft in (300, 1000):
    ML[f"ml_raw_recent{ft}"] = _recent_only(ml_raw, ft)
    ML[f"ml_hybrid_recent{ft}"] = _recent_only(ml_hybrid, ft)
