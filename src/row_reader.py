"""Row-based reading of printed ECG measurements.

A value is accepted only from the label's own row (or, for column tables,
directly below it). Each OCR view is read separately and the views vote.
"""
import re
from collections import Counter

import cv2

# field: (label regex, min, max). Add new machine labels here.
FIELDS = {
    "heart_rate_bpm": (r"^(?:heart\s*rate|vent\.?\s*rate|HR|rate(?!\s*[:\-]?\s*[a-z]))\b\.?", 25, 250),
    "pr_ms": (r"^(?:P\s*-?\s*R(?:\s*INT(?:ERVAL)?)?\b|PRINT\b)", 60, 400),
    "qrs_ms": (r"^QRSD?\b\.?(?!\s*(?:axis|/))(?:\s*DUR(?:ATION)?)?", 40, 250),
    "qt_ms": (r"^Q'?T(?![\w/])(?:\s*INT(?:ERVAL)?)?", 200, 650),
    "qtc_ms": (r"^QTc(?![\w/])(?:\s*INT(?:ERVAL)?)?", 200, 700),
    "axis_P": (r"^P[\s-]*AXIS", -180, 180),
    "axis_QRS": (r"^(?:QRS|R)[\s-]*AXIS", -180, 180),
    "axis_T": (r"^T[\s-]*AXIS", -180, 180),
}
TRIPLE_LABEL = r"^P\s*[/I|l]?\s*QRS\s*[/I|l]?\s*T(?:\s*AX[EI]S)?"
PAIR_LABEL = r"^QT\s*/\s*QT\w*"
FILLER = r"^(?:INT(?:ERVAL)?|DUR(?:ATION)?|ms|ns|bpm|deg|mv|(?-i:[a-z]{1,4}))?[\s:：=.()\[\]°\-]*$"


def _row_text(tokens, label, label_re):
    """Text following the label: inside its box, else the boxes to its right."""
    rest = re.sub(label_re, "", label["text"], count=1, flags=re.I)
    if re.search(r"\d", rest):
        return rest
    h, x, found = label["h"], label["x2"], []
    for t in sorted(tokens, key=lambda t: t["x1"]):
        if t is label or t["x1"] < label["x2"] - 15 or t["h"] > 2 * h:
            continue
        if abs(t["cy"] - label["cy"]) > 0.6 * h or t["x1"] - x > 25 * h:
            continue
        # a unit merged with its value, e.g. ".bpm70." or "msi86"
        text = re.sub(r"^[\W_]*(?:ms|bpm|deg|mv)[^\d\-]{0,2}", "", t["text"], flags=re.I)
        if re.search(FILLER, t["text"], re.I):
            x = t["x2"]
            continue
        if not re.match(r"^[\s:：=/\-]*\d", text):
            break  # another word starts here: stop
        found.append(text)
        x = t["x2"]
    return " ".join(found)


def _below_text(tokens, label):
    """Column tables only: the label must share its row with other headers."""
    h = label["h"]
    headers = [t for t in tokens if t is not label and abs(t["cy"] - label["cy"]) < 0.6 * h
               and re.search(r"^(?:HR|PR|QRS|QT)", t["text"], re.I)]
    if not headers:
        return ""
    below = [t for t in tokens if 0.6 * h < t["cy"] - label["cy"] < 3 * h
             and abs(t["cx"] - label["cx"]) < max(label["w"], t["w"]) * 0.6]
    return min(below, key=lambda t: t["cy"])["text"] if below else ""


def _read_view(tokens):
    out = {}
    for t in sorted(tokens, key=lambda t: t["cy"]):
        if re.search(PAIR_LABEL, t["text"], re.I):
            nums = re.findall(r"(?<![\d.])\d{3}(?![\d.])", _row_text(tokens, t, PAIR_LABEL))
            if len(nums) == 2:
                out.setdefault("qt_ms", int(nums[0]))
                out.setdefault("qtc_ms", int(nums[1]))
            continue
        if re.search(TRIPLE_LABEL, t["text"], re.I):
            text = _row_text(tokens, t, TRIPLE_LABEL)
            m = re.search(r"(?<![\d.])(-?\d{1,3}(?:\.\d)?)/(-?\d{1,3}(?:\.\d)?)/(-?\d{1,3}(?:\.\d)?)(?![\d])", text)
            if m and all(-180 <= float(g) <= 180 for g in m.groups()):
                for axis, g in zip(("P", "QRS", "T"), m.groups()):
                    out.setdefault(f"axis_{axis}", int(round(float(g))))
            continue
        for field, (label_re, lo, hi) in FIELDS.items():
            if field in out or not re.search(label_re, t["text"], re.I):
                continue
            text = _row_text(tokens, t, label_re) or _below_text(tokens, t)
            m = re.match(r"^\D{0,6}?(-?\d{1,3})(?![\d])", text)
            if m and lo <= int(m.group(1)) <= hi:
                out[field] = int(m.group(1))
    return out


def read_measurements(views):
    """views: one token list per OCR view. Returns (values, status)."""
    reads = [_read_view(v) for v in views]
    values, status = {}, {}
    for field in FIELDS:
        votes = Counter(r[field] for r in reads if field in r).most_common()
        if not votes or (len(votes) > 1 and votes[0][1] == votes[1][1]):
            values[field], status[field] = None, "needs_review"
        else:
            values[field] = votes[0][0]
            status[field] = "ok" if votes[0][1] >= 2 and len(votes) == 1 else "needs_review"
    # QTc must roughly agree with QT and heart rate, else do not report it
    hr, qt, qtc = (values[k] for k in ("heart_rate_bpm", "qt_ms", "qtc_ms"))
    if hr and qt and qtc and abs(qtc - qt * (hr / 60) ** 0.5) > 0.1 * qtc:
        values["qtc_ms"], status["qtc_ms"] = None, "needs_review"
        status["qt_ms"] = "needs_review"
    # a QTc with no QT beside it cannot be checked: report it only if views agree
    if values["qtc_ms"] and not values["qt_ms"] and status["qtc_ms"] != "ok":
        values["qtc_ms"] = None
    return values, status


def find_rotation(img, collect_tokens):
    """For a page where nothing was read: find the turn that makes labels and
    values line up. Returns a cv2 rotate code, or None to leave the page as is."""
    scale = min(1.0, 2000 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    best, best_count = None, 1  # need at least 2 values before turning a page
    for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
        values, _ = read_measurements([collect_tokens(cv2.rotate(small, code))])
        count = sum(v is not None for v in values.values())
        if count > best_count:
            best, best_count = code, count
    return best
