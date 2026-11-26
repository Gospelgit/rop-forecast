"""Load and clean the Utah FORGE well 58-32 processed Pason log (1 ft spacing).

Source: Utah FORGE "Drilling Data for Student Competition", DOI 10.15121/1495411, CC BY 4.0.
Output: data/clean/forge_58-32_clean.csv plus a short cleaning report.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "forge_58-32_processed.csv"
CLEAN = ROOT / "data" / "clean" / "forge_58-32_clean.csv"

COLUMNS = {
    "Depth(ft)": "depth_ft",
    "ROP(1 ft)": "rop_fph",
    "weight on bit (k-lbs)": "wob_klb",
    "Rotary Speed (rpm)": "rpm",
    "Surface Torque (psi)": "torque_psi",  # hydraulic top-drive pressure, not ft-lb
    "Pump Press (psi)": "spp_psi",
    "Flow In (gal/min)": "flow_gpm",
    "Hookload (k-lbs)": "hookload_klb",
}

# Rows outside these limits are not on-bottom drilling, or are sensor spikes.
LIMITS = {
    "rop_fph": (0, 1000),
    "wob_klb": (0, 60),
    "rpm": (0, 250),
    "flow_gpm": (0, 1500),
}


def load_clean() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RAW)[list(COLUMNS)].rename(columns=COLUMNS)
    report = {"rows_raw": len(df)}
    keep = pd.Series(True, index=df.index)
    for col, (lo, hi) in LIMITS.items():
        bad = ~df[col].between(lo, hi, inclusive="right")  # zero counts as off-bottom
        report[f"dropped_{col}"] = int((bad & keep).sum())
        keep &= ~bad
    df = df[keep].sort_values("depth_ft").reset_index(drop=True)
    report["rows_clean"] = len(df)
    return df, report


if __name__ == "__main__":
    df, report = load_clean()
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)
    for k, v in report.items():
        print(f"{k:>18}: {v}")
