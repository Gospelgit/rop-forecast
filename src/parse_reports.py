"""Parse WhatsApp rig shift reports into one row per report.

Input : a text file of reports (pasted or a WhatsApp "Export chat" .txt).
Output: data/private/uta64_reports.csv (git-ignored: the reports are confidential).

Each report gives a time window, depth drilled from/to, and the drilling parameters
written by hand. The parser is forgiving about layout (stars, bullets, case, spacing)
and records what it could not read instead of guessing. Sender names from WhatsApp
exports are never stored.

ROP here is shift ROP = footage / window hours. Shift hours include connections,
surveys and circulating, so it understates the bit's on-bottom ROP.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data" / "private"
OUT = PRIVATE / "uta64_reports.csv"

NUM = r"(\d+(?:\.\d+)?)"
SPLIT = re.compile(r"(?=\b\w+\s*-\s*\d+\s+DRILLING UPDATE)", re.I)
DATE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|"
                  r"SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\s+(\d{4})", re.I)
WINDOW = re.compile(r"@\s*(\d{1,3}):(\d{2})\s*[–-]\s*(\d{1,2}):(\d{2})")
DEPTH = re.compile(r"F/\s*(\d+)\s*ft\s*T/\s*(\d+)", re.I)
FIELDS = {
    "flow_gpm": re.compile(r"FLOW(?: RATE)?\s*:\s*" + NUM, re.I),
    "rpm": re.compile(r"\bRPM\s*:?\s*" + NUM, re.I),
    "mud_weight_ppg": re.compile(r"MWT\s*:\s*" + NUM, re.I),
}
SPP = re.compile(r"SPP\s*\((on|off)/(on|off)\)\s*:\s*" + NUM + r"\s*/\s*" + NUM, re.I)
WOB = re.compile(r"WOB\s*:\s*" + NUM + r"\s*[-–]?\s*" + NUM + r"?\s*kips", re.I)
TORQUE = re.compile(r"TORQUE\s*\((on|off)/(on|off)\)\s*:\s*" + NUM + r"\s*-\s*" + NUM
                    + r"\s*/\s*" + NUM + r"\s*-\s*" + NUM, re.I)
STRING = re.compile(r"⬆️\s*" + NUM + r"\s*⬇️\s*" + NUM + r"\s*🔄\s*" + NUM)
LOSS = re.compile(r"DYN LOSS\s*:\s*" + NUM + r"\s*-\s*" + NUM, re.I)
LITH_DEPTH = re.compile(r"LITHOLOGY\s*@\s*(\d+)", re.I)
LITH = {k: re.compile(k + r"\s*:\s*" + NUM + "%", re.I) for k in ("SAND", "CLAY", "LIGNITE")}
SURVEY = re.compile(r"SURVEY\s*@\s*" + NUM, re.I)
INC = re.compile(r"(?:INC|Inclination)\s*:\s*" + NUM, re.I)
AZI = re.compile(r"(?:AZI|Azimuth)\s*:\s*" + NUM, re.I)


def _f(m, i=1):
    return float(m.group(i)) if m else None


def parse_one(text: str) -> dict:
    r, flags = {}, []
    d = DATE.search(text)
    r["date"] = pd.to_datetime(f"{d.group(1)} {d.group(2)} {d.group(3)}", format="%d %B %Y").date() if d else None
    w = WINDOW.search(text)
    if w:
        h0, h1 = int(w.group(1)) % 100, int(w.group(3))  # "@012:00" -> 12
        r["start_hr"], r["end_hr"] = h0, h1
        hours = (h1 - h0) % 24 or 24
        if hours > 12:
            flags.append("bad_window")
            hours = None
        r["hours"] = hours
    else:
        flags.append("no_window")
    dm = DEPTH.search(text)
    if dm:
        r["depth_from"], r["depth_to"] = float(dm.group(1)), float(dm.group(2))
    for k, rx in FIELDS.items():
        r[k] = _f(rx.search(text))
    s = SPP.search(text)
    if s:
        order = (s.group(1).lower(), s.group(2).lower())
        a, b = float(s.group(3)), float(s.group(4))
        r["spp_on_psi"], r["spp_off_psi"] = (a, b) if order[0] == "on" else (b, a)
    wb = WOB.search(text)
    if wb:
        lo, hi = float(wb.group(1)), float(wb.group(2) or wb.group(1))
        r["wob_min_klb"], r["wob_max_klb"] = min(lo, hi), max(lo, hi)
        r["wob_klb"] = (lo + hi) / 2
    t = TORQUE.search(text)
    if t:
        first = (float(t.group(3)) + float(t.group(4))) / 2
        second = (float(t.group(5)) + float(t.group(6))) / 2
        on_first = t.group(1).lower() == "on"
        r["torque_on_kftlb"], r["torque_off_kftlb"] = (first, second) if on_first else (second, first)
    sw = STRING.search(text)
    if sw:
        r["pick_up_klb"], r["slack_off_klb"], r["rotating_klb"] = map(float, sw.groups())
    lo = LOSS.search(text)
    if lo:
        r["loss_bph"] = (float(lo.group(1)) + float(lo.group(2))) / 2
    r["lith_depth"] = _f(LITH_DEPTH.search(text))
    for k, rx in LITH.items():
        r[f"{k.lower()}_pct"] = _f(rx.search(text))
    sv = SURVEY.search(text)
    if sv:
        tail = text[sv.end():]
        r["survey_md"], r["inc_deg"], r["azi_deg"] = float(sv.group(1)), _f(INC.search(tail)), _f(AZI.search(tail))
    r["new_bha"] = bool(re.search(r"M/U .*RIH .*BHA|RIH NEW .*BHA", text, re.I | re.S))
    r["qc_flags"] = flags
    return r


def quality(df: pd.DataFrame) -> pd.DataFrame:
    """Flag values that can't be right, without changing them."""
    df = df.copy()
    df["footage"] = df.depth_to - df.depth_from
    df["rop_shift_fph"] = df.footage / df.hours
    add = lambda mask, name: df.loc[mask, "qc_flags"].apply(lambda f: f.append(name))
    add(df.footage < 0, "negative_footage")       # e.g. F/23981ft typo
    add(df.footage > 400, "implausible_footage")
    add(df.lith_depth > df.depth_to + 500, "lith_depth_typo")  # e.g. @21920ft
    add((df[["spp_on_psi", "spp_off_psi"]].max(axis=1) > 3 * df[["spp_on_psi", "spp_off_psi"]].min(axis=1)), "spp_typo")  # e.g. 460/4300
    add(df.duplicated(["depth_from", "depth_to"], keep="first") & df.depth_from.notna(), "duplicate_footage")
    df["qc_flags"] = df.qc_flags.apply(lambda f: ";".join(f))
    return df


def parse_file(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\[\d{1,2}:\d{2}, [\d/]+\] [^:]+:", "", text)  # drop WhatsApp sender stamps
    parts = [p for p in SPLIT.split(text) if "DRILLING UPDATE" in p.upper()]
    df = pd.DataFrame([parse_one(p) for p in parts])
    return quality(df)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else PRIVATE / "uta64_raw.txt"
    df = parse_file(src)
    out = PRIVATE / ("uta64_reports.csv" if src.name == "uta64_raw.txt" else f"{src.stem}_parsed.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} reports parsed -> {out.name}")
    print(df[["date", "start_hr", "hours", "depth_from", "depth_to", "rop_shift_fph", "wob_klb", "rpm",
              "torque_on_kftlb", "spp_on_psi", "flow_gpm", "inc_deg", "qc_flags"]].to_string())
