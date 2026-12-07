"""Volve check: our models on the USROP benchmark (Tunkiel, Sui & Wiktorski 2020).

USROP = seven Volve wells, ~199k depth-based samples, CC BY-NC-SA 4.0.
Data: https://github.com/AndrzejTunkiel/USROP (clone it into data/raw/usrop/).

We follow the paper's "Continuous Learning" scenario exactly: for each well, train on
the first 577 samples (~30 m), test on the next 577, then train on the first 1,154 and
test on the next 577, and so on to the end of the well. Scored with the paper's key
metric, MAE in m/h over all test samples, plus WMAPE = sum|error| / sum|actual|.

Our model choices mirror the FORGE study, with windows converted to samples
(577 samples ~ 30 m ~ 100 ft):
  persistence        median ROP of the last 577 samples (~100 ft)
  teale_energy       N*T/ROP of the last 577 samples carried forward
  bingham_recent     Bingham fitted on the last 1,731 samples (~300 ft)
  bourgoyne_recent   reduced Bourgoyne-Young on the last 1,731 samples
  ml_raw             gradient boosting on WOB, RPM, torque, SPP, flow; all history
  ml_raw_recent1000  same, last 5,770 samples (~1,000 ft)
  ml_gamma           ml_raw plus gamma ray (added afterwards to test the lithology gap)
Paper reference results (GBR, XGB, RF, AdaBoost, KNN, Bingham) come from the authors'
saved arrays (Code/twd.npy, twd_bing.npy); they used all columns, including depth.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
USROP = ROOT / "data" / "raw" / "usrop"
RESULTS = ROOT / "results"

STEP = 577                      # paper's fixed split, ~30 m
RECENT_PHYS, RECENT_ML = 3 * STEP, 10 * STEP
COLS = {"Measured Depth m": "depth", "Weight on Bit kkgf": "wob", "Average Standpipe Pressure kPa": "spp",
        "Average Surface Torque kN.m": "torque", "Rate of Penetration m/h": "rop",
        "Average Rotary Speed rpm": "rpm", "Mud Flow In L/min": "flow", "USROP Gamma gAPI": "gamma"}
RAW = ["wob", "rpm", "torque", "spp", "flow"]
EPS = 0.1  # floor for logs; the benchmark keeps every sample, including near-zero values


def load_wells():
    files = sorted(USROP.glob("USROP_A *.csv"))
    if not files:
        raise SystemExit(f"No USROP files in {USROP}. Clone https://github.com/AndrzejTunkiel/USROP there.")
    return [pd.read_csv(f).rename(columns=COLS)[list(COLS.values())] for f in files]


def persistence(tr, te):
    return np.full(len(te), tr.rop.tail(STEP).median())


def teale(tr, te):
    r = tr.tail(STEP)
    r = r[(r.rop > EPS) & (r.torque > 0) & (r.rpm > 0)]   # drilling samples only
    if r.empty:
        return persistence(tr, te)
    e = np.median(r.rpm * r.torque / r.rop)
    return (te.rpm * te.torque).to_numpy() / e


def _loglinear(tr, te, cols):
    X = lambda d: np.column_stack([np.ones(len(d))] + [c(d) for c in cols])
    coef, *_ = np.linalg.lstsq(X(tr), np.log(tr.rop.clip(lower=EPS)), rcond=None)
    return np.exp(X(te) @ coef)


def bingham_recent(tr, te):
    tr = tr.tail(RECENT_PHYS)
    # ln(ROP/N) = ln K + a ln W  ->  ROP = K W^a N
    X = lambda d: np.column_stack([np.ones(len(d)), np.log(d.wob.clip(lower=EPS))])
    y = np.log(tr.rop.clip(lower=EPS) / tr.rpm.clip(lower=1))
    coef, *_ = np.linalg.lstsq(X(tr), y, rcond=None)
    return np.exp(X(te) @ coef) * te.rpm.clip(lower=1).to_numpy()


def bourgoyne_recent(tr, te):
    return _loglinear(tr.tail(RECENT_PHYS), te, [
        lambda d: d.depth / 1000, lambda d: np.log(d.wob.clip(lower=EPS)),
        lambda d: np.log(d.rpm.clip(lower=1) / 60), lambda d: d.flow / 1000])


def _gbm():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def ml_raw(tr, te):
    return _gbm().fit(tr[RAW], tr.rop).predict(te[RAW])


def ml_gamma(tr, te):
    """ml_raw plus gamma ray (a rock-type proxy), to test whether lithology closes the gap."""
    cols = RAW + ["gamma"]
    return _gbm().fit(tr[cols], tr.rop).predict(te[cols])


def ml_raw_recent1000(tr, te):
    tr = tr.tail(RECENT_ML)
    return _gbm().fit(tr[RAW], tr.rop).predict(te[RAW])


def clipped(fn):
    """Physics equations can extrapolate to absurd values (exp of a large number, or
    torque / near-zero energy). Clip to the ROP range seen in training, as an engineer
    would. Added after the first run exploded (see project log); applied to physics only."""
    def wrapped(tr, te):
        return np.clip(fn(tr, te), 0, tr.rop.max())
    return wrapped


MODELS = {"persistence": persistence, "teale_energy": clipped(teale), "bingham_recent": clipped(bingham_recent),
          "bourgoyne_recent": clipped(bourgoyne_recent), "ml_raw": ml_raw, "ml_raw_recent1000": ml_raw_recent1000,
          "ml_gamma": ml_gamma}


def continuous(df):
    """Yield (train, test) exactly as the paper's continuous.py does."""
    depth = STEP
    while depth < df.index.max():
        yield df.iloc[:depth], df.iloc[depth:depth + STEP]
        depth += STEP


def run():
    wells = load_wells()
    errs = {m: [[] for _ in wells] for m in MODELS}
    actual = [[] for _ in wells]
    for w, df in enumerate(wells):
        for tr, te in continuous(df):
            actual[w].append(te.rop.to_numpy())
            for name, fn in MODELS.items():
                errs[name][w].append(te.rop.to_numpy() - np.asarray(fn(tr, te)))
        print(f"well {w} done ({len(df)} samples)")
    rows = []
    for name in MODELS:
        e_w = [np.concatenate(e) for e in errs[name]]
        y_w = [np.concatenate(a) for a in actual]
        row = {"model": name}
        for w, (e, y) in enumerate(zip(e_w, y_w)):
            row[f"well_{w}"] = np.mean(np.abs(e))
        e_all, y_all = np.concatenate(e_w), np.concatenate(y_w)
        row["mae_all"] = np.mean(np.abs(e_all))
        row["wmape_all_pct"] = np.sum(np.abs(e_all)) / np.sum(np.abs(y_all)) * 100
        rows.append(row)
    return pd.DataFrame(rows)


def paper_reference():
    code = USROP / "Code"
    if not (code / "twd.npy").exists():
        return pd.DataFrame()
    rows = []
    names = ["paper_GBR", "paper_XGB", "paper_RF", "paper_AdaBoost", "paper_KNN"]
    for n, errs in zip(names, np.load(code / "twd.npy", allow_pickle=True)):
        rows.append(_ref_row(n, errs))
    rows.append(_ref_row("paper_Bingham", np.load(code / "twd_bing.npy", allow_pickle=True)))
    return pd.DataFrame(rows)


def _ref_row(name, errs):
    e_w = [np.concatenate(w) for w in errs]
    row = {"model": name, **{f"well_{i}": np.mean(np.abs(e)) for i, e in enumerate(e_w)}}
    row["mae_all"] = np.mean(np.abs(np.concatenate(e_w)))
    return row


if __name__ == "__main__":
    ours = run()
    ref = paper_reference()
    out = pd.concat([ours, ref], ignore_index=True).sort_values("mae_all")
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "volve_usrop_continuous.csv", index=False)
    print(out.round(2).to_string(index=False))
