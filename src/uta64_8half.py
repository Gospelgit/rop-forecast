"""UTA-64 8-1/2" section (30 Nov - 6 Dec 2026): forecast tests and hole-condition signals.

Reads data/private/uta64_8half_reports.csv (from parse_reports.py) and the 12-1/4"
reports, and writes metrics only to results/ (no raw report values).

Tests (same honest rules as the rest of the repo: train on the past, test on the future):
  A. rolling one-report-ahead inside the 8-1/2" section
  B. transfer: models fitted on the 12-1/4" section, applied to the 8-1/2" section
Signals: report trends around the depths where the wireline logging tool later
hit restrictions (8,236-8,778 ft, 6 Dec).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
PRIV, RES = ROOT / "data" / "private", ROOT / "results"
FEAT = ["wob_klb", "rpm", "flow_gpm", "spp_on_psi", "torque_on_kftlb", "mud_weight_ppg"]
RESTRICTIONS = [8236, 8425, 8514, 8544, 8656, 8686, 8729, 8778]


def load(name):
    d = pd.read_csv(PRIV / name)
    d = d[d.get("is_drilling", True).astype(bool) & d.rop_shift_fph.gt(0)].copy()
    d["ts"] = pd.to_datetime(d.date) + pd.to_timedelta(d.start_hr, unit="h")
    return d.sort_values("ts").reset_index(drop=True)


def ape(y, p):
    return np.abs(p - y) / y * 100


def rolling(d, first=4):
    rows = []
    for i in range(first, len(d)):
        past, y = d.iloc[:i], d.rop_shift_fph.iloc[i]
        X, t = past[FEAT].fillna(past[FEAT].median()), d.loc[[i], FEAT].fillna(past[FEAT].median())
        preds = {
            "persistence": past.rop_shift_fph.iloc[-1],
            "mean_last3": past.rop_shift_fph.iloc[-3:].mean(),
            "ridge_params": float(Ridge(alpha=1.0).fit(X, np.log(past.rop_shift_fph)).predict(t)[0]),
        }
        preds["ridge_params"] = np.exp(preds["ridge_params"])
        for k, p in preds.items():
            rows.append({"test": "A_rolling_8half", "model": k, "md_from": d.depth_from.iloc[i], "ape": ape(y, p), "abs_err_fph": abs(p - y)})
    return rows


def transfer(train, test):
    rows = []
    X = train[FEAT].fillna(train[FEAT].median())
    gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=5).fit(X, np.log(train.rop_shift_fph))
    rid = Ridge(alpha=1.0).fit(X, np.log(train.rop_shift_fph))
    Xt = test[FEAT].fillna(train[FEAT].median())
    preds = {"gbm_from_12in": np.exp(gbm.predict(Xt)), "ridge_from_12in": np.exp(rid.predict(Xt)),
             "last_12in_value": np.full(len(test), train.rop_shift_fph.iloc[-1]),
             "mean_12in": np.full(len(test), train.rop_shift_fph.mean())}
    for k, p in preds.items():
        for y, pp, md in zip(test.rop_shift_fph, p, test.depth_from):
            rows.append({"test": "B_transfer_12to8half", "model": k, "md_from": md, "ape": ape(y, pp), "abs_err_fph": abs(pp - y)})
    return rows


def signals(d):
    """Mean report values in depth bands, to see what the reports showed before the logging restrictions."""
    bands = [(6400, 8236, "above restrictions"), (8236, 8800, "restricted zone 8,236-8,778"), (8800, 10100, "below")]
    out = []
    for lo, hi, name in bands:
        b = d[(d.depth_to > lo) & (d.depth_from < hi)]
        out.append({"band": name, "reports": len(b), "rop_fph": b.rop_shift_fph.mean(), "torque_on": b.torque_on_kftlb.mean(),
                    "loss_bph": b.loss_bph.mean(), "shale_pct": b.shale_pct.mean(), "pick_up_klb": b.pick_up_klb.mean(),
                    "drag_up_minus_rot_klb": (b.pick_up_klb - b.rotating_klb).mean(), "mud_wt_ppg": b.mud_weight_ppg.mean()})
    return pd.DataFrame(out)


if __name__ == "__main__":
    d8, d12 = load("uta64_8half_reports.csv"), load("uta64_reports.csv")
    res = pd.DataFrame(rolling(d8) + transfer(d12, d8))
    summ = res.groupby(["test", "model"]).agg(n=("ape", "size"), mae_fph=("abs_err_fph", "mean"), median_ape=("ape", "median")).round(1).reset_index()
    sig = signals(d8).round(2)
    RES.mkdir(exist_ok=True)
    summ.to_csv(RES / "uta64_8half_summary.csv", index=False)
    sig.to_csv(RES / "uta64_8half_signals.csv", index=False)
    print(f"8-1/2in drilling reports: {len(d8)}, footage {d8.footage.sum():.0f} ft of {10020 - 6485} ft drilled, "
          f"shift ROP median {d8.rop_shift_fph.median():.1f} fph, CV {d8.rop_shift_fph.std() / d8.rop_shift_fph.mean():.2f}")
    print(summ.to_string(index=False))
    print(sig.to_string(index=False))
