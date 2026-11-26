"""Parse Utah FORGE daily drilling reports (PDF) into one row per drilling activity.

Each report has an Operations Summary with lines like
    4:45   11:45   7.00   4,753   3-2-3   Drilled 10-5/8" hole from 4,168' to 4,753
(from, to, elapsed hours, end measured depth, activity code, description).
Code 3-2-3 is drilling. We keep those lines, which gives report-level ROP for each
activity (footage / elapsed hours), the same kind of number a rig report gives.
Pason sensor data for the same well lets us check these numbers against the truth.

Source: Utah FORGE Well 78B-32 Daily Drilling Reports and Logs, DOI 10.15121/1814488.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "forge_78b32"
PDF = RAW / "78B-32-DailyDrillingReports-6-27thru7-31.pdf"
OUT = ROOT / "data" / "clean" / "forge_78b32_ddr_drilling.csv"

DATE = re.compile(r"Report For\s+(\d{2}-[A-Za-z]{3}-\d{2})")
LINE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s+(\d{1,2}):(\d{2})\s+([\d.]+)\s+([\d,]+)\s+(\S+)\s+(.*)$")
FROM_TO = re.compile(r"from\s+([\d,]+)\s*'?\s*(?:ft)?\s*to\s+([\d,]+)", re.I)
DRILL_CODE = "3-2-3"


def pdf_text(path: Path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text(layout=True) or "") for p in pdf.pages)


def parse(text: str) -> pd.DataFrame:
    rows, date = [], None
    for line in text.splitlines():
        d = DATE.search(line)
        if d:
            date = pd.to_datetime(d.group(1), format="%d-%b-%y").date()
            continue
        m = LINE.match(line)
        if not m or date is None:
            continue
        h0, m0, h1, m1, elapsed, end_md, code, desc = m.groups()
        rows.append({"date": date, "start": f"{int(h0):02d}:{m0}", "end": f"{int(h1):02d}:{m1}",
                     "hours": float(elapsed), "end_md_ft": float(end_md.replace(",", "")),
                     "code": code, "desc": desc.strip()})
    ops = pd.DataFrame(rows).drop_duplicates(["date", "start", "end", "end_md_ft", "code"])
    ops = ops.reset_index(drop=True)

    drill = []
    for i, r in ops[ops.code == DRILL_CODE].iterrows():
        ft = FROM_TO.search(r.desc)
        if ft:
            d0 = float(ft.group(1).replace(",", ""))
        else:  # fall back to the previous activity's end depth
            d0 = ops.loc[i - 1, "end_md_ft"] if i > 0 else None
        d1 = r.end_md_ft
        drill.append({**r.to_dict(), "depth_from": d0, "depth_to": d1,
                      "mode": "slide" if "slide" in r.desc.lower() else "rotate"})
    df = pd.DataFrame(drill)
    df["footage"] = df.depth_to - df.depth_from
    df["rop_report_fph"] = df.footage / df.hours
    df["qc_flags"] = ""
    df.loc[df.footage <= 0, "qc_flags"] += "no_footage;"
    df.loc[df.rop_report_fph > 400, "qc_flags"] += "implausible_rop;"
    return df


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else PDF
    df = parse(pdf_text(src))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    ok = df[df.qc_flags == ""]
    print(f"{len(df)} drilling activities, {len(ok)} clean, {ok.footage.sum():,.0f} ft over {ok.hours.sum():.1f} h")
    print(df.qc_flags.value_counts().to_string())
