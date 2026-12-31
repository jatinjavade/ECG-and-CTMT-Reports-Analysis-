"""Lead detection: YOLO boxes, then corrected with the fixed structure of a 12-lead page.
 - columns in one paper strip share the same rows, in standard lead order
 - each lead name appears once
 - a trace row under the lead block is a rhythm strip, never lead I/II/III
Status: detected (model agrees with the grid), corrected (grid renamed it),
estimated (model missed it, box filled from its row and column)."""
import re

import cv2
import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SEQUENCES = {3: [LEADS[0:3], LEADS[3:6], LEADS[6:9], LEADS[9:12]],
             6: [LEADS[0:6], LEADS[6:12]],
             12: [LEADS]}
_MODELS = {}


def load_model(weights="models/yolo_ecg_leads/weights/best.pt"):
    if weights not in _MODELS:
        from ultralytics import YOLO
        _MODELS[weights] = YOLO(weights)
    return _MODELS[weights]


def predict(img, model, conf=0.2):
    res = model.predict(img, conf=conf, iou=0.45, agnostic_nms=True, verbose=False)[0]
    return [(model.names[int(b.cls)], float(b.conf), [int(v) for v in b.xyxy[0]]) for b in res.boxes]


def _merge_halves(boxes):
    """On long traces the model can return two part-boxes for one lead: join them."""
    out = []
    for name, score, b in sorted(boxes, key=lambda x: -x[1]):
        for k, (n2, s2, c) in enumerate(out):
            vert = min(b[3], c[3]) - max(b[1], c[1])
            shared = min(b[2], c[2]) - max(b[0], c[0])
            if n2 != name or vert < 0.6 * min(b[3] - b[1], c[3] - c[1]) or shared <= 0:
                continue
            if shared > 0.9 * min(b[2] - b[0], c[2] - c[0]):
                continue
            out[k] = (n2, s2, [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])])
            break
        else:
            out.append((name, score, b))
    return out


def _cluster(values, gap):
    """Groups indices of values whose sorted neighbours are closer than gap."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    groups = [[order[0]]]
    for i in order[1:]:
        if values[i] - values[groups[-1][-1]] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _cy(b):
    return (b[1] + b[3]) / 2


def _has_trace(gray, box):
    """True when a continuous trace runs through most of the width of the box."""
    x1, y1, x2, y2 = [int(v) for v in box]
    y1, y2 = max(0, y1), min(gray.shape[0], y2)
    x1, x2 = max(0, x1), min(gray.shape[1], x2)
    if y2 - y1 < 20 or x2 - x1 < 50:
        return False
    part = gray[y1:y2, x1:x2]
    dark = (part < min(165, np.median(part) - 45)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    # join the pieces of a trace: only wide pieces count, so text and stamps do not
    covered = np.zeros(x2 - x1, bool)
    for x, y, w, h, area in stats[1:]:
        if w > 0.04 * (x2 - x1) and h < 0.95 * (y2 - y1):
            covered[x:x + w] = True
    return covered.mean() > 0.6


def _assign(gray, cells, pitch, mw, split, forced, shape):
    """One reading of the page for a given strip split."""
    strips = []
    for group in _cluster([_cy(c[2]) for c in cells], split):
        members = [cells[i] for i in group]
        cols = _cluster([(b[0] + b[2]) / 2 for _, _, b in members], 0.3 * mw)
        top = min(_cy(b) for _, _, b in members)
        strips.append({"top": top, "cols": [[(int(round((_cy(members[i][2]) - top) / pitch)), *members[i])
                                              for i in col] for col in cols]})
    strips.sort(key=lambda s: s["top"])
    rows_on_page = max(r for s in strips for c in s["cols"] for r, *_ in c) + 1
    one_column = len(strips) == 1 and len(strips[0]["cols"]) == 1
    size = 12 if one_column and rows_on_page >= 9 else None
    if forced:
        size = forced
    if size is None:  # two columns of six, or columns of three
        six = any(sum(n in seq for _, n, _, _ in c) >= 4 and max(r for r, *_ in c) >= 4
                  and len({n for _, n, _, _ in c} & set(seq[:3])) and len({n for _, n, _, _ in c} & set(seq[3:]))
                  for s in strips for c in s["cols"] for seq in SEQUENCES[6])
        size = 6 if six and max(len(s["cols"]) for s in strips) <= 2 else 3

    best, used_names, pending = {}, set(), []
    for s in strips:
        pending += [(s, c) for c in s["cols"]]
    while pending:
        choice = None
        for k, (s, col) in enumerate(pending):
            starts = [s["start"]] if "start" in s else range(-size + 1, rows_on_page)
            for seq in SEQUENCES[size]:
                if used_names & set(seq):
                    continue
                for start in starts:
                    inside = {r - start: (n, sc, b) for r, n, sc, b in sorted(col, key=lambda x: x[2])
                              if 0 <= r - start < size}
                    if not inside:
                        continue
                    hits = sum(sc for i, (n, sc, b) in inside.items() if n == seq[i])
                    score = hits + 0.15 * len(inside) - 0.1 * abs(start)
                    if choice is None or score > choice[0]:
                        choice = (score, k, seq, start, inside)
        if choice is None:
            break
        _, k, seq, start, inside = choice
        s, col = pending.pop(k)
        s["start"] = start
        used_names |= set(seq)
        x1 = int(np.median([b[0] for *_, b in col]))
        x2 = int(max(b[2] for *_, b in col) if size == 12 else np.median([b[2] for *_, b in col]))
        h = int(np.median([b[3] - b[1] for *_, b in col]))
        anchors = [(i, _cy(b)) for i, (_, _, b) in inside.items()]
        for i, name in enumerate(seq):
            if i in inside:
                n, sc, b = inside[i]
                best[name] = {"lead": name, "box": [x1, b[1], x2, b[3]], "conf": sc,
                              "status": "detected" if n == name else "corrected"}
                continue
            j, y = min(anchors, key=lambda a: abs(a[0] - i))
            yc = y + (i - j) * pitch
            box = [x1, max(0, int(yc - h / 2)), x2, min(shape[0], int(yc + h / 2))]
            if _has_trace(gray, box):
                best[name] = {"lead": name, "box": box, "conf": 0.0, "status": "estimated"}

    score = 0.0
    for d in best.values():
        score += d["conf"] if d["status"] == "detected" else (-0.3 if d["status"] == "corrected" else -0.1)
    return score + 0.3 * len(best), best, strips, size


def _assign_across(gray, cells, pitch, mw):
    cols = _cluster([(b[0] + b[2]) / 2 for _, _, b in cells], 0.3 * mw)
    rows = _cluster([_cy(b) for _, _, b in cells], 0.5 * pitch)
    if len(cols) != 3 or len(rows) != 4:
        return None
    col_of = {i: c for c, group in enumerate(cols) for i in group}
    best = {}
    for r, group in enumerate(rows):
        for i in sorted(group, key=lambda i: cells[i][1]):
            n, sc, b = cells[i]
            name = LEADS[r * 3 + col_of[i]]
            best[name] = {"lead": name, "box": list(b), "conf": sc,
                          "status": "detected" if n == name else "corrected"}
    score = sum(d["conf"] if d["status"] == "detected" else -0.3 for d in best.values())
    score += 0.3 * len(best)
    for r, group in enumerate(rows):
        y = np.median([_cy(cells[i][2]) for i in group])
        h = np.median([cells[i][2][3] - cells[i][2][1] for i in group])
        for c, members in enumerate(cols):
            name = LEADS[r * 3 + c]
            if name in best:
                continue
            box = [int(np.median([cells[i][2][0] for i in members])), int(y - h / 2),
                   int(np.median([cells[i][2][2] for i in members])), int(y + h / 2)]
            if _has_trace(gray, box):
                best[name] = {"lead": name, "box": box, "conf": 0.0, "status": "estimated"}
    return score, best


def layout_leads(img, raw):
    gray = img[:, :, 2]  # red channel: a pink grid fades, dark ink stays
    raw = _merge_halves(raw)
    widths = [b[2] - b[0] for n, _, b in raw if n != "Rhythm_Strip"]
    if len(widths) < 4:
        return {}
    mw = float(np.median(widths))
    mh = float(np.median([b[3] - b[1] for n, _, b in raw if n != "Rhythm_Strip"]))
    long_boxes = [b for n, _, b in raw if b[2] - b[0] > 1.5 * mw]
    cells = [(n, s, b) for n, s, b in raw
             if n != "Rhythm_Strip" and 0.55 * mw <= b[2] - b[0] <= 1.45 * mw]
    if len(cells) < 4:
        return {}

    columns = _cluster([(b[0] + b[2]) / 2 for _, _, b in cells], 0.3 * mw)
    steps = []
    for col in columns:
        ys = sorted(_cy(cells[i][2]) for i in col)
        steps += [d for d in np.diff(ys) if 0.5 * mh < d < 1.6 * mh]
    pitch = float(np.median(steps)) if steps else mh

    # try several ways of splitting the page into paper strips; keep the one the model agrees with most
    options = []
    for factor in ((2.6,) if len(columns) == 1 else (1.25, 1.6, 2.6)):
        for forced in (None, 3):
            options.append(_assign(gray, cells, pitch, mw, factor * pitch, forced, img.shape))
    _, best, strips, size = max(options, key=lambda o: o[0])

    # 4 rows x 3 leads, read across: I II III / aVR aVL aVF / V1 V2 V3 / V4 V5 V6
    across = _assign_across(gray, cells, pitch, mw)
    top_row = [d for n, d in across[1].items() if n in LEADS[:3] and d["status"] == "detected"] if across else []
    if across and (len(top_row) >= 2 or across[0] > max(o[0] for o in options)):
        return across[1]

    # rhythm strips: long traces in the row(s) right under each lead block
    found = []
    for s in strips:
        if "start" not in s:
            continue
        xs = [b for c in s["cols"] for *_, b in c]
        x1, x2 = int(min(b[0] for b in xs)), int(max(b[2] for b in xs))
        h = int(np.median([b[3] - b[1] for b in xs]))
        for extra in range(3):
            yc = s["top"] + (s["start"] + size + extra) * pitch
            box = [x1, int(yc - h / 2), x2, int(min(img.shape[0], yc + h / 2))]
            model_box = [b for b in long_boxes if abs(_cy(b) - yc) < 0.6 * pitch]
            on_lead = any(min(box[2], d["box"][2]) - max(box[0], d["box"][0]) > 0 and
                          min(box[3], d["box"][3]) - max(box[1], d["box"][1]) > 0.6 * h for d in best.values())
            # a lead row just below means this is a missed lead row, not a rhythm strip
            lead_below = any(0 < _cy(d["box"]) - yc < 1.5 * pitch for d in best.values())
            if (on_lead or lead_below) and not model_box:
                break
            if model_box:
                found.append((model_box[0], "detected"))
            elif size != 12 and _has_trace(gray, box):
                found.append((box, "estimated"))
                break
            else:
                break
    for i, (box, status) in enumerate(found):
        name = "Rhythm_Strip" if i == 0 else f"Rhythm_Strip_{i + 1}"
        best[name] = {"lead": name, "box": [int(v) for v in box], "conf": 0.0, "status": status}
    return best


def orientation_from_model(img, model):
    """Rotation cue: how many different leads the model finds at each turn."""
    codes = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    scores = {}
    for ang, code in codes.items():
        im = img if code is None else cv2.rotate(img, code)
        per = {}
        for name, score, _ in predict(im, model, 0.25):
            per[name] = max(per.get(name, 0), score)
        scores[ang] = round(sum(per.values()), 2)
    return scores


# ---------- page-level corrections ----------

def _trace_box(gray, x1, x2, y_from, y_to, row, height, leads, widen=True):
    """Looks for a rhythm strip between y_from and y_to. The box spans the whole lead block
    and is as tall as a lead box. Returns None for lead rows, text and empty paper."""
    H, W = gray.shape
    x1, x2 = max(0, int(x1)), min(W, int(x2))
    y_from, y_to = max(0, int(y_from)), min(H, int(y_to))
    if y_to - y_from < 0.4 * row or x2 - x1 < 100:
        return None
    band = gray[y_from:y_to, x1:x2].astype(float)
    paper, ink = np.median(band), np.percentile(band, 2)
    if paper - ink < 40:
        return None
    mask = (band < paper - 0.42 * (paper - ink)).astype(np.uint8)
    soft = cv2.dilate(mask, np.ones((5, 3), np.uint8)).astype(np.float32)
    h, w = soft.shape
    offsets = np.arange(-3, 4)
    rows = np.arange(h)
    score = soft[:, 0].copy()
    back = np.zeros((h, w), np.int16)
    for x in range(1, w):
        stack = np.full((len(offsets), h), -1e9, np.float32)
        for k, o in enumerate(offsets):
            src = rows + o
            ok = (src >= 0) & (src < h)
            stack[k, ok] = score[src[ok]] - 0.02 * abs(o)
        best = stack.argmax(axis=0)
        back[:, x] = offsets[best]
        score = stack[best, rows] + soft[:, x]
    path = np.zeros(w, int)
    path[-1] = int(score.argmax())
    for x in range(w - 1, 0, -1):
        path[x - 1] = np.clip(path[x] + back[path[x], x], 0, h - 1)
    on = soft[path, np.arange(w)]

    parts = np.array_split(np.arange(w), 30)
    good = [on[p].mean() > 0.7 for p in parts]
    runs = []
    for i, ok in enumerate(good):
        if not ok:
            continue
        if runs and i - runs[-1][1] <= 3:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    if not runs:
        return None
    i, j = max(runs, key=lambda r: r[1] - r[0])
    if j - i + 1 < 14:
        return None
    a, b = int(parts[i][0]), int(parts[j][-1])
    base = int(np.median(path[a:b]))
    low, high = max(0, base - int(0.25 * height)), min(h, base + int(0.6 * height))
    profile = np.convolve(mask[low:high, a:b].sum(axis=1).astype(float), np.ones(5) / 5, mode="same")
    if len(profile) and profile.max() > 1.25 * mask[max(0, base - 2):base + 3, a:b].sum(axis=1).mean():
        base = low + int(profile.argmax())
    if base > h - 0.15 * row and y_to < H and widen:
        # the line sits on the window edge: look a little further down, once
        return _trace_box(gray, x1, x2, y_from, y_to + int(0.4 * row), row, height, leads, widen=False)
    mid = y_from + base
    # a row that already holds a lead is not a rhythm strip
    for d in leads:
        bx1, by1, bx2, by2 = d["box"]
        if min(bx2, x2) - max(bx1, x1) > 0.3 * (bx2 - bx1) and abs((by1 + by2) / 2 - mid) < max(0.6 * row, 0.55 * height):
            return None
    beats, last = 0, -10 ** 6
    for x in range(a, b):
        y = path[x]
        lo, hi = y, y
        while lo > max(0, base - int(0.7 * row)) and soft[lo - 1, x]:
            lo -= 1
        while hi < min(h - 1, base + int(0.7 * row)) and soft[hi + 1, x]:
            hi += 1
        if hi - lo > 0.22 * row or abs(y - base) > 0.2 * row:
            if x - last > 0.15 * row:
                beats += 1
            last = x
    if beats < 3 or mask[path, np.arange(w)][a:b].mean() < 0.1:
        return None

    # mostly inked: the strip runs the full width of the lead block
    if np.mean(good) >= 0.7:
        left, right = x1, x2
    else:
        left, right = x1 + a, x1 + b
    near = gray[max(0, int(mid - 0.35 * row)):int(mid + 0.35 * row), :]
    inked = (near < paper - 0.3 * (paper - ink)).any(axis=0)
    step = max(10, (x2 - x1) // 40)
    while right < W and right < x2 + 0.12 * (x2 - x1) and inked[right:right + step].mean() > 0.75:
        right = min(W, right + step)
    quality = float(mask[path, np.arange(w)][a:b].mean())
    return [int(max(0, left - 0.005 * W)), int(max(0, mid - 0.58 * height)),
            int(min(W, right + 5)), int(min(H, mid + 0.42 * height))], quality


def _single_column(img, raw):
    """12 rows x 1: join all part-boxes of a row and name the rows in standard order."""
    W = img.shape[1]
    boxes = [(n, s, b) for n, s, b in raw if n != "Rhythm_Strip"]
    if len(boxes) < 10 or np.median([b[2] - b[0] for *_, b in boxes]) < 0.5 * W:
        return None
    mh = float(np.median([b[3] - b[1] for *_, b in boxes]))
    rows = _cluster([_cy(b) for *_, b in boxes], 0.45 * mh)
    if len(rows) != 12:
        return None
    x1 = int(min(b[0] for *_, b in boxes))
    x2 = int(max(b[2] for *_, b in boxes))
    best = {}
    for name, group in zip(LEADS, rows):
        members = [boxes[i] for i in group]
        y = float(np.median([_cy(b) for *_, b in members]))
        top = max(members, key=lambda m: m[1])
        best[name] = {"lead": name, "box": [x1, int(y - mh / 2), x2, int(y + mh / 2)], "conf": top[1],
                      "status": "detected" if top[0] == name else "corrected"}
    return best


def _chest_2x2(img, raw, best):
    """A lower paper strip holding V3 V5 / V4 V6."""
    cells = [(n, s, b) for n, s, b in _merge_halves(raw) if n in ("V3", "V4", "V5", "V6")]
    if len(cells) < 3:
        return best
    mw = float(np.median([b[2] - b[0] for *_, b in cells]))
    mh = float(np.median([b[3] - b[1] for *_, b in cells]))
    cols = _cluster([(b[0] + b[2]) / 2 for *_, b in cells], 0.3 * mw)
    rows = _cluster([_cy(b) for *_, b in cells], 0.5 * mh)
    if len(cols) != 2 or len(rows) != 2:
        return best
    right = {cells[i][0] for i in cols[1]}
    left = {cells[i][0] for i in cols[0]}
    # only this block reads V3 on the left and V5 / V6 on the right
    if not ("V3" in left and right and right <= {"V5", "V6"}):
        return best
    for name, c, r in (("V3", 0, 0), ("V4", 0, 1), ("V5", 1, 0), ("V6", 1, 1)):
        xs = [cells[i][2] for i in cols[c]]
        y = np.median([_cy(cells[i][2]) for i in rows[r]])
        here = [cells[i] for i in cols[c] if i in rows[r]]
        score = max((m[1] for m in here), default=0.0)
        status = "estimated" if not here else ("detected" if here[0][0] == name else "corrected")
        best[name] = {"lead": name, "conf": score, "status": status,
                      "box": [int(min(b[0] for b in xs)), int(y - mh / 2),
                              int(max(b[2] for b in xs)), int(y + mh / 2)]}
    return best


def _align_rows(best):
    for left, right in ((LEADS[0:3], LEADS[3:6]), (LEADS[6:9], LEADS[9:12])):
        if not all(n in best for n in left + right):
            continue
        # only when the other two rows already line up can one box have slid
        drift = [abs(_cy(best[b]["box"]) - _cy(best[a]["box"])) / (best[a]["box"][3] - best[a]["box"][1])
                 for a, b in zip(left, right)]
        if sorted(drift)[1] > 0.22:
            continue
        for a, b in zip(left, right):
            p, q = best[a]["box"], best[b]["box"]
            if q[0] < p[2] - 0.2 * (p[2] - p[0]):
                continue  # not side by side
            h = p[3] - p[1]
            if 0.28 * h < abs(_cy(q) - _cy(p)) < 0.9 * h:
                best[b]["box"] = [q[0], p[1], q[2], p[3]]
    return best


def _align_six(best):
    pairs = [(a, b) for a, b in zip(LEADS[0:6], LEADS[6:12]) if a in best and b in best]
    if len(pairs) < 6:
        return best
    size = float(np.median([best[a]["box"][3] - best[a]["box"][1] for a, _ in pairs]))
    side = all(best[b]["box"][0] > best[a]["box"][2] - 0.2 * size for a, b in pairs)
    drift = [(_cy(best[b]["box"]) - _cy(best[a]["box"])) / size for a, b in pairs]
    if not side or sum(abs(d) < 0.18 for d in drift) < 3:
        return best
    for (a, b), d in zip(pairs, drift):
        if 0.22 < abs(d) < 0.9:
            p, q = best[a]["box"], best[b]["box"]
            best[b]["box"] = [q[0], p[1], q[2], p[3]]
    return best


def _snap_to_ink(gray, box, row, next_top, last):
    """Moves a strip box to a nearby line only if that line is clearly more continuous."""
    x1, y1, x2, y2 = [int(v) for v in box]
    mid = int(y1 + 0.58 * (y2 - y1))
    top = max(0, int(max(last + 0.45 * row, mid - 0.7 * row)))
    bottom = int(min(gray.shape[0], mid + 0.9 * row, next_top - 0.3 * row))
    half = max(3, int(0.12 * row))
    if bottom - top < 2 * half:
        return box
    part = gray[max(0, top - half):min(gray.shape[0], bottom + half), x1:x2].astype(float)
    paper, ink = np.median(part), np.percentile(part, 6)
    base = max(0, top - half)

    def cover(c):
        band = gray[max(0, c - half):c + half + 1, x1:x2]
        return float((band < ink + 0.5 * (paper - ink)).any(axis=0).mean()) if band.size else 0.0

    centres = range(max(top, base + half), bottom, 3)
    if not centres:
        return box
    scores = [cover(c) for c in centres]
    best = max(scores)
    if best < 0.85 or best < cover(mid) + 0.15:
        return box
    good = [c for c, v in zip(centres, scores) if v >= best - 0.02]
    shift = int(np.median(good)) - mid
    return [x1, max(0, y1 + shift), x2, min(gray.shape[0], y2 + shift)]


def _place_rhythm(img, best):
    """Re-finds every rhythm strip from the ink, under each block of leads."""
    gray = img[:, :, 2]
    leads = [d for n, d in best.items() if not n.startswith("Rhythm")]
    if len(leads) < 8:
        return best
    from_model = []
    for n in [n for n in best if n.startswith("Rhythm")]:
        if best[n]["status"] == "detected":
            from_model.append(best[n]["box"])
        del best[n]
    h = float(np.median([d["box"][3] - d["box"][1] for d in leads]))
    ys = sorted(_cy(d["box"]) for d in leads)
    steps = [s for s in np.diff(ys) if 0.6 * h < s < 1.7 * h]
    pitch = float(np.median(steps)) if steps else h
    blocks = [[leads[i]["box"] for i in g] for g in _cluster([_cy(d["box"]) for d in leads], 1.6 * pitch)]
    blocks.sort(key=lambda g: min(b[1] for b in g))
    count = 0
    for k, block in enumerate(blocks):
        x1, x2 = min(b[0] for b in block), max(b[2] for b in block)
        last = max(_cy(b) for b in block)
        # strips on one page can have different row spacing
        own = [d for d in np.diff(sorted(_cy(b) for b in block))
               if 0.6 * np.median([b[3] - b[1] for b in block]) < d < 1.7 * np.median([b[3] - b[1] for b in block])]
        row = float(np.median(own)) if own else pitch
        next_top = min((min(_cy(b) for b in g) for g in blocks[k + 1:]), default=img.shape[0] + pitch)
        box, quality = None, 0.0
        for reach in (1.35, 1.8, 2.3):
            found = _trace_box(gray, x1, x2, last + 0.45 * row, min(last + reach * row, next_top - 0.3 * row),
                               row, float(np.median([b[3] - b[1] for b in block])), leads)
            # a wider search replaces a nearer hit only when it is clearly a more solid line
            if found and (box is None or found[1] > 1.25 * quality):
                box, quality = found
        status = "estimated"
        if not box:  # the model saw a strip just below these leads
            seen = [b for b in from_model if 0.4 * row < _cy(b) - last < 2.4 * row and _cy(b) < next_top]
            if seen:
                box, status = [min(seen[0][0], x1), seen[0][1], max(seen[0][2], x2), seen[0][3]], "detected"
        if box:
            area = (box[2] - box[0]) * (box[3] - box[1])
            covered = sum(max(0, min(box[2], d["box"][2]) - max(box[0], d["box"][0])) *
                          max(0, min(box[3], d["box"][3]) - max(box[1], d["box"][1])) for d in leads)
            if covered > 0.45 * area:
                box = None  # it lies on top of lead rows, so it is not a separate strip
        if box:
            # a real strip is on ECG paper: about as much grid texture as the lead boxes
            def texture(b):
                part = gray[b[1]:b[3], b[0]:b[2]].astype(float)
                if part.size == 0:
                    return 0.0
                # share of pixel steps that show any grid or ink detail
                return float((np.abs(np.diff(part, axis=1)) > 4).mean() + (np.abs(np.diff(part, axis=0)) > 4).mean())
            usual = float(np.median([texture(d["box"]) for d in leads]))
            if usual > 0 and texture(box) < 0.4 * usual:
                box = None
        if box:
            box = _snap_to_ink(gray, box, row, next_top, last)
        if box:
            count += 1
            name = "Rhythm_Strip" if count == 1 else f"Rhythm_Strip_{count}"
            best[name] = {"lead": name, "box": box, "conf": 0.0, "status": status}
    return best


def _restore_model_boxes(raw, best):
    """A confident model box beats a missing, renamed or guessed one if its place is free."""
    widths = [d["box"][2] - d["box"][0] for n, d in best.items() if n in LEADS]
    if not widths:
        return best
    usual = float(np.median(widths))
    for n, s, b in sorted(_merge_halves(raw), key=lambda x: -x[1]) * 5:
        if n not in LEADS or s < 0.45:
            continue
        width = b[2] - b[0]
        # a narrower column is fine if three boxes agree on it; a lone narrow box is not
        peers = sum(abs(c[0] - b[0]) < 0.1 * usual and 0.8 * width <= c[2] - c[0] <= 1.2 * width
                    for _, _, c in _merge_halves(raw))
        if not 0.75 * usual <= width <= 1.35 * usual and peers < 3:
            continue
        if n in best and best[n]["status"] == "detected":
            continue
        area = (b[2] - b[0]) * (b[3] - b[1])
        clash = any(max(0, min(b[2], d["box"][2]) - max(b[0], d["box"][0])) *
                    max(0, min(b[3], d["box"][3]) - max(b[1], d["box"][1])) > 0.4 * area
                    for m, d in best.items() if m != n and m in LEADS)
        if not clash:
            best[n] = {"lead": n, "box": list(b), "conf": s, "status": "detected"}
    return best


def _fill_sibling_column(raw, best):
    """Side-by-side columns share rows: a complete column places the one to its right."""
    raw = [r for r in _merge_halves(raw) if r[0] != "Rhythm_Strip"]
    for left, right in ((LEADS[0:3], LEADS[3:6]), (LEADS[6:9], LEADS[9:12]), (LEADS[0:6], LEADS[6:12])):
        if not all(n in best for n in left):
            continue
        boxes = [best[n]["box"] for n in left]
        h = float(np.median([b[3] - b[1] for b in boxes]))
        w = float(np.median([b[2] - b[0] for b in boxes]))
        ys = [_cy(b) for b in boxes]
        if any(b - a < 0.5 * h for a, b in zip(ys, ys[1:])):
            continue  # these leads are not stacked in one column
        edge = max(b[2] for b in boxes)
        beside = {r[0] for r in raw for y in ys
                  if edge - 0.15 * w < r[2][0] < edge + 0.35 * w and abs(_cy(r[2]) - y) < 0.5 * h}
        if not beside & set(right):
            continue  # the column to the right holds something else (6 x 2 layout)
        for name, y in zip(right, ys):
            if name in best and abs(_cy(best[name]["box"]) - y) < 0.55 * h:
                continue
            near = [r for r in raw if edge - 0.15 * w < r[2][0] < edge + 0.35 * w
                    and abs(_cy(r[2]) - y) < 0.5 * h and 0.4 * w < r[2][2] - r[2][0] < 1.4 * w]
            if near:
                n, score, b = max(near, key=lambda r: r[1])
                best[name] = {"lead": name, "box": list(b), "conf": score,
                              "status": "detected" if n == name else "corrected"}
    return best


def read_page(img, raw, ocr=None):
    """Pixel rules assume one page size, so read a resized copy and scale the boxes back."""
    scale = 2400.0 / max(img.shape[:2])
    if 0.85 <= scale <= 1.15:
        return _read_at_working_size(img, raw, ocr)
    small = cv2.resize(img, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    best = _read_at_working_size(small, [(n, s, [int(v * scale) for v in b]) for n, s, b in raw], ocr)
    for d in best.values():
        d["box"] = [int(round(v / scale)) for v in d["box"]]
    return best


def detect_leads(img, model, ocr=None, conf=0.2):
    raw = predict(img, model, conf)
    return read_page(img, raw, ocr)


def _trim_tall(raw):
    """A box covering about two rows keeps only its first row."""
    heights = [b[3] - b[1] for n, _, b in raw if n != "Rhythm_Strip"]
    if not heights:
        return raw
    mh = float(np.median(heights))
    return [(n, s, [b[0], b[1], b[2], int(b[1] + mh)] if n != "Rhythm_Strip" and b[3] - b[1] > 1.45 * mh else b)
            for n, s, b in raw]


def _strip_above(img, best, x1, x2, text_top, h):
    """The search landed on printed text: is there a continuous trace just above it?"""
    lead_boxes = [d["box"] for m, d in best.items() if m in LEADS]
    if not lead_boxes:
        return None
    last = max(_cy(b) for b in lead_boxes)
    y1, y2 = int(max(last + 0.4 * h, text_top - h)), int(text_top)
    if y2 - y1 < 0.75 * h or (y1 + y2) / 2 < last + 0.75 * h:
        return None
    part = img[y1:y2, x1:x2, 2].astype(float)
    paper, ink = np.median(part), np.percentile(part, 2)
    dark = part < ink + 0.55 * (paper - ink)
    if paper - ink < 40 or dark.any(axis=0).mean() < 0.85:
        return None
    return [x1, y1, x2, y2]


def _drop_text_strips(img, best, ocr):
    """A printed line of words can look like a trace. Read each strip and reject text."""
    for n in [n for n in best if n.startswith("Rhythm")]:
        x1, y1, x2, y2 = best[n]["box"]
        # read in pieces, so small print on a very wide crop is not lost
        h, w = y2 - y1, x2 - x1
        covered, settings, text_top = 0.0, False, h
        for i in range(3):
            part = img[y1:y2, x1 + i * w // 3:x1 + (i + 1) * w // 3]
            result, _ = ocr(part, use_cls=False)
            for box, text, conf in result or []:
                middle = 0.2 * h < (box[0][1] + box[2][1]) / 2 < 0.8 * h
                on_line = abs((box[0][1] + box[2][1]) / 2 / h - 0.58) < 0.13
                if on_line and re.search(r"(?<!m)mm[i/!l1]?[s5]|[0-9]hz|semip", text.lower().replace(" ", "")):
                    settings = True
                if middle and float(conf) > 0.8 and sum(ch.isalpha() for ch in text) >= 4:
                    covered += (box[1][0] - box[0][0]) / w
                if float(conf) > 0.8 and sum(ch.isalpha() for ch in text) >= 2:
                    text_top = min(text_top, int(box[0][1]))
        if covered >= 0.25 or settings:
            del best[n]
            above = _strip_above(img, best, x1, x2, y1 + text_top, h)
            if above:
                best[n] = {"lead": n, "box": above, "conf": 0.0, "status": "estimated"}
    return best


def _read_at_working_size(img, raw, ocr=None):
    raw = _trim_tall(raw)
    single = _single_column(img, raw)
    if single:
        return single
    best = _restore_model_boxes(raw, _fill_sibling_column(raw, _chest_2x2(img, raw, layout_leads(img, raw))))
    best = _place_rhythm(img, _align_six(_align_rows(best)))
    if sum(n in LEADS and d["status"] == "detected" for n, d in best.items()) < 8:
        return {}  # unreadable layout: report failure rather than guess names
    if not ocr:
        return best
    had = any(n.startswith("Rhythm") for n in best)
    best = _drop_text_strips(img, best, ocr)
    seen = [b for n, _, b in raw if n == "Rhythm_Strip"]
    if had and seen and not any(n.startswith("Rhythm") for n in best):
        leads = [d["box"] for n, d in best.items() if n in LEADS]
        b = max(seen, key=lambda r: r[2] - r[0])
        if leads and _cy(b) > max(_cy(q) for q in leads):
            best["Rhythm_Strip"] = {"lead": "Rhythm_Strip", "conf": 0.0, "status": "detected",
                                    "box": [min(q[0] for q in leads), b[1], max(q[2] for q in leads), b[3]]}
    return best
