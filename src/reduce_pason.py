"""Shrink the FORGE 78B-32 Pason 1-second file (~411 MB, ~2.9M rows) to two small tables.

  data/clean/forge_78b32_pason_1min.csv   one row per minute: hole depth at the end of the
                                          minute, seconds on bottom, and mean drilling
                                          parameters while on bottom
  data/clean/forge_78b32_pason_1ft.csv    one row per foot of new hole: time spent drilling
                                          it, on-bottom ROP (1 ft / hours), mean parameters

"On bottom" = bit within 1 ft of hole depth, WOB > 0, and the sensor ROP > 0.
Pason writes -999.25 for missing values; those become NaN.
Reads in chunks, so it runs on an ordinary laptop.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "forge_78b32"
CLEAN = ROOT / "data" / "clean"

COLS = {"Hole Depth (feet)": "hole_depth", "Bit Depth (feet)": "bit_depth",
        "Rate Of Penetration (ft_per_hr)": "rop", "Weight on Bit (klbs)": "wob",
        "Rotary RPM (RPM)": "rpm", "Standpipe Pressure (psi)": "spp", "Rotary Torque (kft_lb)": "torque",
        "Hook Load (klbs)": "hookload", "Differential Pressure (psi)": "diff_p",
        "Total Pump Output (gal_per_min)": "flow", "Gamma (api)": "gamma"}
PARAMS = ["rop", "wob", "rpm", "spp", "torque", "flow", "diff_p", "gamma", "hookload"]


def chunks(path, size=500_000, nrows=None):
    for c in pd.read_csv(path, chunksize=size, low_memory=False, nrows=nrows):
        c = c.replace(-999.25, np.nan)
        c["time"] = pd.to_datetime(c["YYYY/MM/DD"] + " " + c["HH:MM:SS"], format="%Y/%m/%d %H:%M:%S")
        c = c.rename(columns=COLS)[["time"] + list(COLS.values())]
        c["on_bottom"] = ((c.hole_depth - c.bit_depth).abs() <= 1.0) & (c.wob > 0) & (c.rop > 0)
        yield c


def reduce(path: Path, nrows=None):
    minute_parts, foot_parts = [], []
    for c in chunks(path, nrows=nrows):
        c["minute"] = c.time.dt.floor("min")
        ob = c[c.on_bottom]
        g = c.groupby("minute")
        m = pd.DataFrame({"hole_depth": g.hole_depth.max(), "on_bottom_s": g.on_bottom.sum()})
        og = ob.groupby("minute")
        for p in PARAMS:
            m[f"{p}_sum"] = og[p].sum()
            m[f"{p}_n"] = og[p].count()
        minute_parts.append(m)
        ob = ob.assign(foot=np.floor(ob.hole_depth).astype(int))
        f = ob.groupby("foot").agg(t_first=("time", "min"), on_bottom_s=("time", "size"),
                                   **{f"{p}_sum": (p, "sum") for p in PARAMS},
                                   **{f"{p}_n": (p, "count") for p in PARAMS})
        foot_parts.append(f)

    # combine chunk pieces (a minute or a foot can straddle two chunks)
    m = pd.concat(minute_parts)
    agg = {"hole_depth": "max", "on_bottom_s": "sum"}
    agg.update({c: "sum" for c in m.columns if c.endswith(("_sum", "_n"))})
    m = m.groupby(level=0).agg(agg)
    out_m = pd.DataFrame({"hole_depth": m.hole_depth, "on_bottom_s": m.on_bottom_s})
    for p in PARAMS:
        out_m[p] = m[f"{p}_sum"] / m[f"{p}_n"].replace(0, np.nan)

    f = pd.concat(foot_parts)
    f = f.groupby(level=0).agg({"t_first": "min", "on_bottom_s": "sum",
                                **{f"{p}_sum": "sum" for p in PARAMS},
                                **{f"{p}_n": "sum" for p in PARAMS}})
    out_f = pd.DataFrame({"t_first": f.t_first, "on_bottom_s": f.on_bottom_s})
    out_f["rop_time_fph"] = 3600.0 / f.on_bottom_s      # 1 ft divided by hours spent on it
    for p in PARAMS:
        out_f[p] = f[f"{p}_sum"] / f[f"{p}_n"].replace(0, np.nan)
    return out_m.reset_index(names="minute"), out_f.reset_index(names="depth_ft")


if __name__ == "__main__":
    import sys
    src = next(RAW.glob("*1 sec*.csv"))
    m, f = reduce(src, nrows=int(sys.argv[1]) if len(sys.argv) > 1 else None)
    CLEAN.mkdir(parents=True, exist_ok=True)
    m.to_csv(CLEAN / "forge_78b32_pason_1min.csv", index=False)
    f.to_csv(CLEAN / "forge_78b32_pason_1ft.csv", index=False)
    print(f"minutes: {len(m):,} ({m.minute.min()} to {m.minute.max()}); on-bottom hours {m.on_bottom_s.sum()/3600:.1f}")
    print(f"feet: {len(f):,} ({f.depth_ft.min()} to {f.depth_ft.max()} ft)")
