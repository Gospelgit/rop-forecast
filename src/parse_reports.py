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
    "flow_gpm": re.compile(r"(?:FLOW(?: RATE)?|F/R)\s*:\s*" + NUM, re.I),
    "rpm": re.compile(r"\bRPM\s*:?\s*" + NUM, re.I),
    "mud_weight_ppg": re.compile(r"MWT(?:\s*in/out)?\s*:\s*" + NUM, re.I),
}
SPP = re.compile(r"SPP\s*\((on|off)/(on|off)\)\s*:\s*" + NUM + r"\s*/\s*" + NUM, re.I)
WOB = re.compile(r"WOB\s*:\s*" + NUM + r"\s*[-–]?\s*" + NUM + r"?\s*(?:kips|klb)", re.I)
# 8-1/2" section format: "SPP on/off:2330/2230psi", "TORQ: 7-10/6-8kft-lb" (on first, then off)
SPP2 = re.compile(r"SPP\s*on/off\s*:\s*" + NUM + r"\s*/\s*" + NUM, re.I)
TORQ2 = re.compile(r"TORQ\s*:\s*" + NUM + r"\s*-\s*" + NUM + r"\s*/\s*" + NUM + r"\s*-\s*" + NUM, re.I)
SLIDE = re.compile(r"Slide\s*F/?\s*(\d+)\s*ft\s*T/\s*(\d+)", re.I)
BG = re.compile(r"\bBG\s*:\s*" + NUM + r"\s*-\s*" + NUM, re.I)
MAXGAS = re.compile(r"Max(?:imum)? gas[^\n]*?(\d{3,5})\s*unit", re.I)
SECTION = re.compile(r"(\d+-\d/\d|\d+)\"\s*(?:DIR\s*)?HOLE OPERATION", re.I)
DRILLING = re.compile(r"\b(?:drill(?:ing|ed)|drlg)\b[^\n]*?\bhole", re.I)
TORQUE = re.compile(r"TORQUE\s*\((on|off)/(on|off)\)\s*:\s*" + NUM + r"\s*-\s*" + NUM
                    + r"\s*/\s*" + NUM + r"\s*-\s*" + NUM, re.I)
STRING = re.compile(r"⬆️\s*" + NUM + r"\s*⬇️\s*" + NUM + r"\s*🔄\s*" + NUM)
LOSS = re.compile(r"DYN LOSS\s*:\s*" + NUM + r"\s*-\s*" + NUM, re.I)
LITH_DEPTH = re.compile(r"LITHOLOGY\s*@\s*(\d+)", re.I)
LITH = {k: re.compile(k + r"\s*:\s*" + NUM + "%", re.I) for k in ("SAND", "CLAY", "LIGNITE")}
LITH2 = {"sand": re.compile(r"SAND\s*STONE\s*:\s*" + NUM + "%", re.I), "shale": re.compile(r"SHALE\s*:\s*" + NUM + "%", re.I)}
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
    s2 = SPP2.search(text)
    if s2 and not s:
        r["spp_on_psi"], r["spp_off_psi"] = float(s2.group(1)), float(s2.group(2))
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
    t2 = TORQ2.search(text)
    if t2 and not t:
        r["torque_on_kftlb"] = (float(t2.group(1)) + float(t2.group(2))) / 2
        r["torque_off_kftlb"] = (float(t2.group(3)) + float(t2.group(4))) / 2
    sw = STRING.search(text)
    if sw:
        r["pick_up_klb"], r["slack_off_klb"], r["rotating_klb"] = map(float, sw.groups())
    lo = LOSS.search(text)
    if lo:
        r["loss_bph"] = (float(lo.group(1)) + float(lo.group(2))) / 2
    r["lith_depth"] = _f(LITH_DEPTH.search(text))
    for k, rx in LITH.items():
        r[f"{k.lower()}_pct"] = _f(rx.search(text))
    for k, rx in LITH2.items():
        v = _f(rx.search(text))
        if v is not None:
            r[f"{k}_pct"] = v
    sec = SECTION.search(text)
    r["section"] = sec.group(1) if sec else None
    r["is_drilling"] = bool(DRILLING.search(text))
    r["slide"] = bool(re.search(r"\bslide\b", text, re.I))
    sl = SLIDE.findall(text)
    r["slide_ft"] = sum(float(b) - float(a) for a, b in sl) if sl else None
    bg = BG.search(text)
    r["bg_units"] = (float(bg.group(1)) + float(bg.group(2))) / 2 if bg else None
    mg = MAXGAS.search(text)
    r["max_gas_units"] = float(mg.group(1)) if mg else None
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
    if "is_drilling" in df and (~df.is_drilling.astype(bool)).any():  # tripping/logging reports: depths are not footage drilled
        df.loc[~df.is_drilling.astype(bool), "footage"] = None
    df["rop_shift_fph"] = df.footage / df.hours
    add = lambda mask, name: df.loc[mask, "qc_flags"].apply(lambda f: f.append(name))
    add(df.footage < 0, "negative_footage")       # e.g. F/23981ft typo
    add(df.footage > 400, "implausible_footage")
    add(df.lith_depth > df.depth_to + 500, "lith_depth_typo")  # e.g. @21920ft
    add((df[["spp_on_psi", "spp_off_psi"]].max(axis=1) > 3 * df[["spp_on_psi", "spp_off_psi"]].min(axis=1)), "spp_typo")  # e.g. 460/4300
    add(df.duplicated(["depth_from", "depth_to"], keep="first") & df.depth_from.notna(), "duplicate_footage")
    df["qc_flags"] = df.qc_flags.apply(lambda f: ";".join(f))
    return df


CORRECTIONS = PRIVATE / "corrections.csv"


def apply_corrections(df: pd.DataFrame, path: Path = CORRECTIONS) -> pd.DataFrame:
    """Apply hand-agreed fixes from a CSV (date, start_hr, field, value, reason).

    Fixes live in a separate file so every change to the raw reports is visible and
    reversible. field == "drop" removes the report. All matching uses the original
    date and start hour, so fixes are applied before any change to start_hr.
    """
    if not path.exists():
        return df.assign(corrected="")
    fixes = pd.read_csv(path, dtype={"date": str})
    df = df.assign(corrected="", _key=df.date.astype(str) + "|" + df.start_hr.astype("Int64").astype(str))
    drop = set()
    for _, f in fixes.iterrows():
        key = f"{f.date}|{int(f.start_hr)}"
        hit = df._key == key
        if not hit.any():
            if f.date in set(df.date.astype(str)):
                print(f"WARNING: correction not matched: {key} {f.field}")
            continue
        if f.field == "drop":
            drop |= set(df.index[hit])
        else:
            df.loc[hit, f.field] = float(f.value)
        df.loc[hit, "corrected"] += f"{f.field}:{f.reason}; "
    return df.drop(index=list(drop)).drop(columns="_key").reset_index(drop=True)


def parse_file(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\[\d{1,2}:\d{2}, [\d/]+\] [^:]+:", "", text)  # drop WhatsApp sender stamps
    text = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", text)  # 10,020ft -> 10020ft
    parts = [p for p in SPLIT.split(text) if "DRILLING UPDATE" in p.upper()]
    parts = list(dict.fromkeys(p.strip() for p in parts))  # a report pasted twice counts once
    flagged = quality(pd.DataFrame([parse_one(p) for p in parts]))  # raw text, for the record
    fixed = apply_corrections(pd.DataFrame([parse_one(p) for p in parts]))
    # re-check from scratch after corrections: only window flags carry over if hours are still missing
    fixed["qc_flags"] = [[f for f in fl if fl and pd.isna(h)] for fl, h in zip(fixed.qc_flags, fixed.hours)]
    return flagged, quality(fixed)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else PRIVATE / "uta64_raw.txt"
    raw, df = parse_file(src)
    stem = "uta64" if src.name == "uta64_raw.txt" else src.stem.replace("_raw", "")
    raw.to_csv(PRIVATE / f"{stem}_reports_raw.csv", index=False)
    out = PRIVATE / f"{stem}_reports.csv"
    df.to_csv(out, index=False)
    print(f"{len(raw)} reports parsed, {len(df)} after corrections -> {out.name}")
    print(df[["date", "start_hr", "hours", "depth_from", "depth_to", "rop_shift_fph", "wob_klb", "rpm",
              "torque_on_kftlb", "spp_on_psi", "flow_gpm", "inc_deg", "qc_flags"]].to_string())
