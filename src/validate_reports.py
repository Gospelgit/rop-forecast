"""Gap 2: do numbers written in daily drilling reports match the sensors?

For each drilling activity in the FORGE 78B-32 daily reports (from parse_forge_ddr.py)
we take the same time window and the same depth range from the Pason sensor data
(from reduce_pason.py) and compare:

  report ROP          footage written in the report / elapsed hours written in the report
  sensor ROP, elapsed hole depth gained in the sensor data / the same elapsed hours
                      (checks the report's depths and times)
  sensor ROP, on-bottom  footage / hours the bit was actually on bottom over that depth range
                      (the bit's true drilling speed)

The ratio of report ROP to on-bottom ROP is the share of reported drilling time the
bit really spent on bottom (connections, surveys and reaming eat the rest).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"


def load():
    ddr = pd.read_csv(CLEAN / "forge_78b32_ddr_drilling.csv", parse_dates=["date"])
    ddr = ddr[ddr.qc_flags.isna() | (ddr.qc_flags == "")].copy()
    ddr["t0"] = ddr.date + pd.to_timedelta(ddr.start + ":00")
    ddr["t1"] = ddr.t0 + pd.to_timedelta(ddr.hours, unit="h")
    m = pd.read_csv(CLEAN / "forge_78b32_pason_1min.csv", parse_dates=["minute"]).set_index("minute")
    f = pd.read_csv(CLEAN / "forge_78b32_pason_1ft.csv")
    return ddr.reset_index(drop=True), m, f


def compare(ddr, m, f):
    m = m.copy()
    m["hole_depth"] = m.hole_depth.cummax()   # depth of new hole never goes back
    rows = []
    for r in ddr.itertuples():
        before = m.loc[:r.t0 - pd.Timedelta(minutes=1), "hole_depth"]
        win = m.loc[r.t0:r.t1 - pd.Timedelta(minutes=1)]
        if before.empty or win.empty:
            continue
        gained = win.hole_depth.iloc[-1] - before.iloc[-1]
        feet = f[(f.depth_ft >= r.depth_from) & (f.depth_ft < r.depth_to)]
        ob_hours = feet.on_bottom_s.sum() / 3600
        w = lambda p: np.average(feet[p], weights=feet.on_bottom_s) if feet[p].notna().any() else np.nan
        rows.append({
            "date": r.date.date(), "start": r.start, "hours": r.hours, "mode": r.mode,
            "depth_from": r.depth_from, "depth_to": r.depth_to,
            "footage_report": r.footage, "footage_sensor_window": gained,
            "rop_report": r.rop_report_fph,
            "rop_sensor_elapsed": gained / r.hours,
            "rop_sensor_onbottom": r.footage / ob_hours if ob_hours > 0 else np.nan,
            "onbottom_share": ob_hours / r.hours,
            "feet_covered": len(feet),
            "wob_sensor": w("wob"), "rpm_sensor": w("rpm"), "torque_sensor": w("torque"),
            "flow_sensor": w("flow"), "spp_sensor": w("spp"), "gamma_sensor": w("gamma"),
        })
    return pd.DataFrame(rows)


def summarise(c):
    def pct(a, b):
        return float(np.median(np.abs(a - b) / b) * 100)
    ok = c.dropna(subset=["rop_sensor_onbottom"])
    return {
        "activities": len(c),
        "footage_report_total": c.footage_report.sum(),
        "footage_sensor_total": c.footage_sensor_window.sum(),
        "median_pct_diff_footage": pct(c.footage_report, c.footage_sensor_window.replace(0, np.nan)),
        "median_pct_diff_rop_report_vs_sensor_elapsed": pct(c.rop_report, c.rop_sensor_elapsed.replace(0, np.nan)),
        "median_ratio_report_to_onbottom": float((ok.rop_report / ok.rop_sensor_onbottom).median()),
        "median_onbottom_share": float(c.onbottom_share.median()),
        "spearman_report_vs_onbottom": float(ok.rop_report.corr(ok.rop_sensor_onbottom, method="spearman")),
        "pearson_log_report_vs_onbottom": float(np.log(ok.rop_report).corr(np.log(ok.rop_sensor_onbottom))),
    }


if __name__ == "__main__":
    ddr, m, f = load()
    c = compare(ddr, m, f)
    RESULTS.mkdir(exist_ok=True)
    c.to_csv(RESULTS / "forge_78b32_report_vs_sensor.csv", index=False)
    s = summarise(c)
    pd.Series(s).to_csv(RESULTS / "forge_78b32_report_vs_sensor_summary.csv", header=["value"])
    for k, v in s.items():
        print(f"{k:>45}: {v:,.3f}" if isinstance(v, float) else f"{k:>45}: {v}")


def shift_windows(ddr, m, hours=3):
    """WhatsApp-style shift ROP: footage in each fixed 3-hour clock window / 3 hours.

    Report footage per window = report activities clipped to the window (footage spread
    evenly over each activity's time). Compared with the bit's on-bottom ROP over the
    footage the sensors recorded in that window.
    """
    m = m.copy()
    m["hole_depth"] = m.hole_depth.cummax()
    start, end = ddr.t0.min().floor("D"), ddr.t1.max().ceil("D")
    rows = []
    for w0 in pd.date_range(start, end, freq=f"{hours}h"):
        w1 = w0 + pd.Timedelta(hours=hours)
        a = ddr[(ddr.t1 > w0) & (ddr.t0 < w1)]
        if a.empty:
            continue
        overlap = (a.t1.clip(upper=w1) - a.t0.clip(lower=w0)).dt.total_seconds() / 3600
        rep_ft = float((a.footage * overlap / a.hours).sum())
        win = m.loc[w0:w1 - pd.Timedelta(minutes=1)]
        before = m.loc[:w0 - pd.Timedelta(minutes=1), "hole_depth"]
        if win.empty or before.empty:
            continue
        sen_ft = win.hole_depth.iloc[-1] - before.iloc[-1]
        ob_h = win.on_bottom_s.sum() / 3600
        if sen_ft <= 0 or ob_h <= 0:
            continue
        rows.append({"window_start": w0, "footage_report": rep_ft, "footage_sensor": sen_ft,
                     "rop_shift_report": rep_ft / hours, "rop_shift_sensor": sen_ft / hours,
                     "rop_onbottom": sen_ft / ob_h, "onbottom_share": ob_h / hours})
    return pd.DataFrame(rows)


def run_shift(ddr, m):
    s = shift_windows(ddr, m)
    s.to_csv(RESULTS / "forge_78b32_shift_windows.csv", index=False)
    pct = lambda a, b: float(np.median(np.abs(a - b) / b) * 100)
    out = {
        "windows": len(s),
        "median_pct_diff_footage_report_vs_sensor": pct(s.footage_report, s.footage_sensor),
        "median_onbottom_share": float(s.onbottom_share.median()),
        "median_ratio_shift_to_onbottom": float((s.rop_shift_sensor / s.rop_onbottom).median()),
        "spearman_shift_report_vs_onbottom": float(s.rop_shift_report.corr(s.rop_onbottom, method="spearman")),
        "cv_shift_rop": float(s.rop_shift_sensor.std() / s.rop_shift_sensor.mean()),
        "cv_onbottom_rop": float(s.rop_onbottom.std() / s.rop_onbottom.mean()),
    }
    pd.Series(out).to_csv(RESULTS / "forge_78b32_shift_summary.csv", header=["value"])
    print("\n3-hour shift windows:")
    for k, v in out.items():
        print(f"{k:>45}: {v:,.3f}" if isinstance(v, float) else f"{k:>45}: {v}")


if __name__ == "__main__":
    run_shift(ddr, m)
