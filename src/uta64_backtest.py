"""UTA-64 (Nigerian onshore well) ROP forecasting from WhatsApp shift reports.

Reports stop on 29 Oct and resume on 5 Nov (no data recorded in between). When they
resume, drilling restarts at 1,348 ft with a new bit and motor, so the record has two
segments that can't be joined into one depth series:
  segment 1: 24-29 Oct, 247 to 3,894 ft
  segment 2:  7-15 Nov, 1,348 to 5,248 ft

Test A, rolling in time: after each report, predict the next HORIZON reports using only
          earlier reports (12 hours ahead with 3-hour reports). Each segment is rolled on
          its own, because its history is the footage above it in the same hole.
Test B, segment 1 -> segment 2: train only on segment 1 and predict all of segment 2,
          which was drilled later. "offset" uses segment 1's ROP at the same depth, the
          way engineers use a nearby well to plan the next one.

Target: shift ROP = footage / report hours (includes connections and surveys).
Torque is in kft-lb here (FORGE reports psi), so Teale's energy has different units
but the method is the same.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "private" / "uta64_reports.csv"
RESULTS = ROOT / "results"

HORIZON = 4          # reports ahead (about 12 hours)
MIN_HISTORY = 6      # reports before the first forecast
FEATS = ["wob_klb", "rpm", "torque_on_kftlb", "spp_on_psi", "flow_gpm"]


def load() -> pd.DataFrame:
    d = pd.read_csv(DATA, parse_dates=["date"])
    d = d[d.footage > 0].copy()
    d["segment"] = np.where(d.date < "2026-11-01", 1, 2)
    d["depth_ft"] = d.depth_to
    d["rop_fph"] = d.rop_shift_fph
    d["energy"] = d.rpm * d.torque_on_kftlb / d.rop_fph
    return d.sort_values(["date", "start_hr"]).reset_index(drop=True)


# ---- models: (train, test) -> predicted ROP ----
def persistence(tr, te):
    return np.full(len(te), tr.rop_fph.tail(2).median())


def teale(tr, te):
    e = tr.energy.dropna().tail(2).median()
    return (te.rpm * te.torque_on_kftlb).to_numpy() / e


def power_law(tr, te):
    tr = tr.tail(8)
    X = lambda d: np.column_stack([np.ones(len(d)), np.log(d.wob_klb.clip(lower=0.5)), np.log(d.rpm)])
    coef, *_ = np.linalg.lstsq(X(tr), np.log(tr.rop_fph), rcond=None)
    return np.exp(X(te) @ coef)


def ml(tr, te, with_depth=False):
    cols = FEATS + (["depth_ft"] if with_depth else [])
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                                      min_samples_leaf=3, l2_regularization=1.0, random_state=0)
    m.fit(tr[cols], np.log(tr.rop_fph))
    return np.exp(m.predict(te[cols]))


def offset(tr, te):
    """Segment-1 ROP at the same depth (only meaningful in test B)."""
    t = tr.sort_values("depth_ft")
    return np.interp(te.depth_ft, t.depth_ft, t.rop_fph)


ROLLING = {"persistence": persistence, "teale_energy": teale, "power_law_recent": power_law, "ml_raw": ml}
TRANSFER = {"persistence": persistence, "teale_energy": teale, "offset_same_depth": offset,
            "ml_raw": ml, "ml_with_depth": lambda tr, te: ml(tr, te, with_depth=True)}


def _score(y, p):
    return {"mae_fph": float(np.mean(np.abs(y - p))),
            "mdape_pct": float(np.median(np.abs(y - p) / y) * 100)}


def test_a(d):
    rows = []
    for seg, s in d.groupby("segment"):
        s = s.reset_index(drop=True)
        for i in range(MIN_HISTORY, len(s) - 1):
            tr, te = s.iloc[:i], s.iloc[i:i + HORIZON]
            for name, fn in ROLLING.items():
                rows.append({"segment": seg, "origin_report": i, "model": name,
                             **_score(te.rop_fph.to_numpy(), fn(tr, te))})
    return pd.DataFrame(rows)


def test_b(d):
    tr, te = d[d.segment == 1], d[d.segment == 2]
    return pd.DataFrame([{"model": n, "n_test": len(te), **_score(te.rop_fph.to_numpy(), f(tr, te))}
                         for n, f in TRANSFER.items()])


if __name__ == "__main__":
    d = load().dropna(subset=FEATS)
    print(f"{len(d)} drilling reports: segment 1 = {(d.segment == 1).sum()}, segment 2 = {(d.segment == 2).sum()}")
    a, b = test_a(d), test_b(d)
    RESULTS.mkdir(exist_ok=True)
    a.to_csv(RESULTS / "uta64_rolling.csv", index=False)
    b.to_csv(RESULTS / "uta64_transfer.csv", index=False)
    sa = a.groupby("model").agg(mdape_pct=("mdape_pct", "mean"), mae_fph=("mae_fph", "mean"),
                                worst_pct=("mdape_pct", "max"), n_forecasts=("mdape_pct", "size"))
    print("\nTest A, rolling 12 h ahead within each segment:")
    print(sa.sort_values("mdape_pct").round(1).to_string())
    print("\nTest B, train on segment 1, predict segment 2:")
    print(b.sort_values("mdape_pct").round(1).to_string(index=False))
