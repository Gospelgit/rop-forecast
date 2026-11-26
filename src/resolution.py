"""Resolution test: how much predictive power is lost at rig-report resolution?

Rig reports (like the UTA-64 WhatsApp updates) give one line of numbers per 3-hour
shift: footage drilled, and typical WOB, RPM, torque, pressure and flow. FORGE gives
one row per foot. Here we turn FORGE into report-like 3-hour chunks and compare, on
the SAME target (chunk ROP):

  fine    models trained on the 1 ft data; their 1 ft predictions are turned into a
          chunk ROP as footage / predicted time.
  report  the same models trained only on the 3-hour chunks.

FORGE has no clock, so time comes from the data: each foot takes 1/ROP hours. That
counts on-bottom time only. Real shifts also include connections, surveys and
circulating, so real reports are coarser and noisier than these chunks. This test is
therefore a best case for report-level data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import bourgoyne, persistence, teale_energy
from load_forge import CLEAN, load_clean
from ml_models import ml_raw

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

CHUNK_HOURS = 3.0
FIRST_ORIGIN_FT, BLOCK_FT = 1000, 500
FEATURES = ["wob_klb", "rpm", "torque_psi", "spp_psi", "flow_gpm"]


def make_chunks(df: pd.DataFrame, hours: float = CHUNK_HOURS) -> tuple[pd.DataFrame, pd.Series]:
    """Group consecutive feet into chunks of about `hours` of on-bottom drilling."""
    step = df.depth_ft.diff().fillna(1.0).clip(upper=5.0)  # cap gaps left by cleaning
    t = step / df.rop_fph
    chunk_id = (t.cumsum() // hours).astype(int)
    g = df.assign(step=step, t=t, chunk=chunk_id).groupby("chunk")
    chunks = pd.DataFrame({
        "depth_from": g.depth_ft.min(),
        "depth_ft": g.depth_ft.max(),          # report convention: depth at end of shift
        "footage": g.step.sum(),
        "hours": g.t.sum(),
        **{c: g[c].median() for c in FEATURES},
        "wob_min": g.wob_klb.min(), "wob_max": g.wob_klb.max(),
    })
    chunks["rop_fph"] = chunks.footage / chunks.hours
    return chunks.reset_index(drop=True), chunk_id


def recent_rows(train: pd.DataFrame, ft: float, min_rows: int) -> pd.DataFrame:
    """Rows within `ft` of the bottom, widened if needed to at least `min_rows`."""
    r = train[train.depth_ft > train.depth_ft.max() - ft]
    return r if len(r) >= min_rows else train.tail(min_rows)


# Same models as the main backtest; the report versions need minimum row counts
# because a 300 ft window may hold only one or two 3-hour chunks.
def fine_models():
    return {
        "persistence": persistence,
        "teale_energy": teale_energy,
        "bourgoyne_recent": lambda tr, te: bourgoyne(recent_rows(tr, 300, 50), te),
        "ml_raw_recent1000": lambda tr, te: ml_raw(recent_rows(tr, 1000, 200), te),
    }


def report_persistence(tr, te):
    return np.full(len(te), recent_rows(tr, 100, 1).rop_fph.median())


def report_teale(tr, te):
    r = recent_rows(tr, 100, 1)
    return (te.rpm * te.torque_psi).to_numpy() / np.median(r.rpm * r.torque_psi / r.rop_fph)


def report_ml(tr, te):
    from sklearn.ensemble import HistGradientBoostingRegressor
    r = recent_rows(tr, 1000, 15)
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                                      min_samples_leaf=5, l2_regularization=1.0, random_state=0)
    m.fit(r[FEATURES], np.log(r.rop_fph))
    return np.exp(m.predict(te[FEATURES]))


def report_models():
    return {
        "persistence": report_persistence,
        "teale_energy": report_teale,
        "bourgoyne_recent": lambda tr, te: bourgoyne(recent_rows(tr, 300, 8), te),
        "ml_raw_recent1000": report_ml,
    }


def run(df: pd.DataFrame) -> pd.DataFrame:
    chunks, chunk_id = make_chunks(df)
    df = df.assign(chunk=chunk_id.to_numpy(),
                   step=df.depth_ft.diff().fillna(1.0).clip(upper=5.0))
    rows, origin = [], FIRST_ORIGIN_FT
    while origin < df.depth_ft.max():
        # a test chunk must start below the origin, so nothing in it was seen in training
        test_c = chunks[(chunks.depth_from > origin) & (chunks.depth_from <= origin + BLOCK_FT)]
        if len(test_c) >= 2:
            y = test_c.rop_fph.to_numpy()
            fine_train = df[df.depth_ft <= origin]
            fine_test = df[df.chunk.isin(test_c.index)]
            for name, fn in fine_models().items():
                p = fn(fine_train, fine_test)
                pred_t = (fine_test.step / p).groupby(fine_test.chunk).sum()
                p_chunk = (test_c.footage / pred_t.reindex(test_c.index)).to_numpy()
                rows.append(_score(origin, name, "fine", y, p_chunk))
            report_train = chunks[chunks.depth_ft <= origin]
            for name, fn in report_models().items():
                rows.append(_score(origin, name, "report", y, fn(report_train, test_c)))
        origin += BLOCK_FT
    return pd.DataFrame(rows)


def _score(origin, model, resolution, y, p):
    return {"origin_ft": origin, "model": model, "resolution": resolution, "n_chunks": len(y),
            "mae_fph": float(np.mean(np.abs(y - p))),
            "mdape_pct": float(np.median(np.abs(y - p) / y) * 100)}


if __name__ == "__main__":
    df = pd.read_csv(CLEAN) if CLEAN.exists() else load_clean()[0]
    chunks, _ = make_chunks(df)
    print(f"{len(chunks)} report-like chunks, median footage {chunks.footage.median():.0f} ft")
    res = run(df)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "resolution_test.csv", index=False)
    s = res.groupby(["model", "resolution"]).agg(
        mdape_pct=("mdape_pct", "mean"), mae_fph=("mae_fph", "mean"),
        worst_block_pct=("mdape_pct", "max")).round(1).unstack("resolution")
    s.to_csv(RESULTS / "resolution_summary.csv")
    print(s.to_string())
