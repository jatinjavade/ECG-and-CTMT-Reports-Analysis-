import re
import cv2
import numpy as np
from src.row_reader import find_rotation, read_measurements
from src.ocr_helper import extract_ocr_results


def clean_ocr_text(raw_text: str) -> str:
    """Normalizes common ECG machine OCR misreads & dotted/merged BPL labels."""
    text = re.sub(r"P\s*\.\s*R\s*\.?", "PR", raw_text, flags=re.IGNORECASE)
    text = re.sub(r"Q\s*\.\s*R\s*\.\s*S\s*\.?", "QRS", text, flags=re.IGNORECASE)
    text = text.replace("ORS", "QRS").replace("O-R-S", "QRS").replace("0RS", "QRS")
    # Normalize BPL 'QTQTeBz' / 'QT/QTcz' / 'QT/QTcBz' / 'OTC' / 'QTC'
    text = re.sub(r"QT\s*[/\\\-]?\s*QT[cez]\s*B?[az]*", "QT/QTcBz", text, flags=re.IGNORECASE)
    text = text.replace("OTC", "QTc").replace("QTo", "QTc").replace("QTC", "QTc").replace("QTcB", "QTc")
    text = text.replace("ΟΤ", "QT").replace("0T", "QT")
    # Normalize BPL 'PQRS/T' -> 'P/QRS/T'
    text = re.sub(r"\bP\s*[/\\\-]?\s*QRS\s*[/\\\-]?\s*T\b", "P/QRS/T", text, flags=re.IGNORECASE)
    text = text.replace("bpn", "bpm").replace("bpa", "bpm").replace("bom", "bpm").replace("BPM", "bpm")
    text = text.replace("mS", "ms").replace("MS", "ms").replace("mV", "mv").replace("MV", "mv")
    return text.strip()


def _box_metrics(bbox):
    """Returns (x1, y1, x2, y2, cx, cy, w, h) from RapidOCR 4-point polygon."""
    pts = np.array(bbox, dtype=np.float32)
    x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return x1, y1, x2, y2, (x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h


def _generate_ocr_views(bgr_img: np.ndarray) -> list[np.ndarray]:
    """
    Generates 3 complementary views so OCR reads:
      View 1: Clean black or blue printed text (CLAHE contrast-boosted)
      View 2: Black or blue text hidden under RED / PURPLE / VIOLET stamps (Red-channel isolation)
      View 3: Black/dark text hidden under BLUE / CYAN stamps (Max-RGB + saturation suppression)
    """
    b, g, r = cv2.split(bgr_img)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    v1 = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    v2 = cv2.cvtColor(clahe.apply(r), cv2.COLOR_GRAY2BGR)

    max_rgb = np.maximum(np.maximum(b, g), r)
    bright_stamp = (s > 55) & (v > 85)
    v3_clean = max_rgb.copy()
    v3_clean[bright_stamp] = 255
    v3 = cv2.cvtColor(clahe.apply(v3_clean), cv2.COLOR_GRAY2BGR)

    return [v1, v2, v3]


def _collect_spatial_tokens(view_img: np.ndarray) -> list[dict]:
    """
    Runs RapidOCR on:
      1) Full lead-masked view (catches any layout/sidebar/middle text)
      2) 2x Lanczos-upscaled connected text strips (boosts small 8pt digit recall anywhere on page)
    Deduplicates overlapping detections while keeping exact page coordinates.
    """
    H, W = view_img.shape[:2]
    raw_items = list(extract_ocr_results(view_img))

    gray = cv2.cvtColor(view_img, cv2.COLOR_BGR2GRAY)
    ink = (gray < 215).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, W // 25), max(18, H // 60)))
    dilated = cv2.dilate(ink, kernel, iterations=1)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated)

    for lbl_idx in range(1, num_labels):
        rx, ry, rw, rh, area = stats[lbl_idx]
        if rw < 30 or rh < 10 or area < 250:
            continue
        pad = 14
        x1, y1 = max(0, rx - pad), max(0, ry - pad)
        x2, y2 = min(W, rx + rw + pad), min(H, ry + rh + pad)
        crop = view_img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
        for sub_box, sub_txt, sub_conf in extract_ocr_results(up):
            mapped_box = [[pt[0] / 2.0 + x1, pt[1] / 2.0 + y1] for pt in sub_box]
            raw_items.append((mapped_box, sub_txt, sub_conf))

    tokens = []
    for bbox, txt, conf in raw_items:
        cleaned = clean_ocr_text(txt)
        if not cleaned:
            continue
        x1, y1, x2, y2, cx, cy, w, h = _box_metrics(bbox)
        duplicate = False
        for t in tokens:
            if abs(t["cx"] - cx) < 22 and abs(t["cy"] - cy) < 16:
                if conf > t["conf"] + 0.04 or len(cleaned) > len(t["text"]):
                    t.update({
                        "text": cleaned,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "cx": cx, "cy": cy, "w": w, "h": h,
                        "conf": conf,
                    })
                duplicate = True
                break
        if not duplicate:
            tokens.append({
                "text": cleaned,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": cx, "cy": cy, "w": w, "h": h,
                "conf": conf,
            })

    return tokens


def _find_spatial_value(tokens, label_regex, value_regex, min_val=None, max_val=None):
    """
    Finds a parameter anywhere on the page by checking:
      1) Same OCR box (e.g., 'PR: 158 ms' or 'HR 76')
      2) Nearest box to the RIGHT on the same horizontal row
      3) Nearest box DIRECTLY BELOW in stacked columnar tables
    """
    for lbl in tokens:
        if not re.search(label_regex, lbl["text"], re.IGNORECASE):
            continue

        # 1. Check inside the same OCR box first
        m_same = re.search(
            rf"(?:{label_regex})[\s:=\-\|\._\(\)/]*(?:ms|bpm|deg|mv)?[\s:=\-\|\._\(\)/]*({value_regex})",
            lbl["text"],
            re.IGNORECASE,
        )
        if m_same:
            val = float(m_same.group(1))
            if (min_val is None or val >= min_val) and (max_val is None or val <= max_val):
                return m_same.group(1)

        # 2. Search spatial neighbors (right-adjacent OR stacked underneath)
        candidates = []
        for cand in tokens:
            if cand is lbl:
                continue
            if re.search(r"mm/s|mm/mv|Hz|AC50|SEMIP|V2\.|Hospital|Pune|Barshi", cand["text"], re.IGNORECASE):
                continue
            m_val = re.search(rf"\b({value_regex})\b", cand["text"])
            if not m_val:
                continue
            val = float(m_val.group(1))
            if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
                continue

            dx = cand["x1"] - lbl["x2"]
            dy = cand["cy"] - lbl["cy"]
            cx_diff = abs(cand["cx"] - lbl["cx"])

            # Same row to the right (supports wide 2-column BPL/Schiller tables up to 750 px)
            if abs(dy) <= max(28.0, lbl["h"] * 1.0) and -15.0 <= dx <= 750.0:
                score = abs(dy) * 3.0 + max(0.0, dx)
                candidates.append((score, m_val.group(1)))
            # Stacked directly below label (2-row table headers anywhere on page)
            elif 6.0 <= dy <= max(120.0, lbl["h"] * 4.0) and cx_diff <= max(130.0, lbl["w"] * 1.5):
                score = dy * 2.0 + cx_diff * 2.5
                candidates.append((score, m_val.group(1)))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]

    return None


def parse_ecg_telemetry(upright_img_path, lead_boxes=None):
    img = cv2.imread(upright_img_path)
    if img is None:
        return {}

    applied_rotation = 0
    if lead_boxes:
        for (x1, y1, x2, y2) in lead_boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), -1)

    tokens = []
    views = [_collect_spatial_tokens(v) for v in _generate_ocr_views(img)]
    if all(v is None for v in read_measurements(views)[0].values()):
        code = find_rotation(img, _collect_spatial_tokens)
        if code is not None:
            applied_rotation = {cv2.ROTATE_90_CLOCKWISE: 90, cv2.ROTATE_180: 180,
                                cv2.ROTATE_90_COUNTERCLOCKWISE: 270}[code]
            img = cv2.rotate(img, code)
            views = [_collect_spatial_tokens(v) for v in _generate_ocr_views(img)]
    for view in views:
        for tc in (dict(t) for t in view):
            matched = False
            for to in tokens:
                if abs(to["cx"] - tc["cx"]) < 24 and abs(to["cy"] - tc["cy"]) < 18:
                    if tc["conf"] > to["conf"] + 0.04 or len(tc["text"]) > len(to["text"]):
                        to.update(tc)
                    matched = True
                    break
            if not matched:
                tokens.append(tc)

    tokens.sort(key=lambda t: (round(t["cy"] / 20.0), t["x1"]))
    lines = [t["text"] for t in tokens]
    full_text = " | ".join(lines)

    SEP = r"(?:[\s:=\-\|\._\(\)]{0,25}(?:ms|bpm|deg|degrees|mv)?[\s:=\-\|\._\(\)]{0,25})"
    MID_SEP = r"[\s/\\,\-\|]{1,10}"

    telemetry = {
        "heart_rate_bpm": None,
        "pr_ms": None,
        "qrs_ms": None,
        "qt_ms": None,
        "qtc_ms": None,
        "axes_deg": {"P": None, "QRS": None, "T": None},
        "rv5_sv1_mv": None,
        "paper_speed_mms": 25,
        "chest_gain_scale": 1.0,
        "minnesota_codes": [],
        "machine_impression": [],
        "header_status": "FOUND",
        "applied_rotation_deg": applied_rotation,
        "raw_ocr_lines": lines,
    }

    # 1. Calibration & Split-Gain Detection
    if re.search(r"10\s*/\s*5\s*mm/mv|\b5\s*mm/mv", full_text, re.IGNORECASE):
        telemetry["chest_gain_scale"] = 2.0
    if re.search(r"50\s*mm/s", full_text, re.IGNORECASE) and not re.search(r"25\s*mm/s", full_text, re.IGNORECASE):
        telemetry["paper_speed_mms"] = 50

    # 2-5. HR, PR, QRS, QT, QTc: row-based reading with agreement between views
    values, status = read_measurements(views)
    for key in ("heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms"):
        telemetry[key] = values[key]
    telemetry["field_status"] = status

    # 6. P / QRS / T Axes come only from their own rows (row_reader)
    for axis in ("P", "QRS", "T"):
        if values[f"axis_{axis}"] is not None:
            telemetry["axes_deg"][axis] = values[f"axis_{axis}"]

    # 7. Voltage Sum RV5 + SV1 (mV)
    volt_str = _find_spatial_value(
        tokens,
        r"(?:R\(?V5\)?\s*\+\s*S\(?V1\)?|S\(?V1\)?\s*\+\s*R\(?V5\)?)",
        r"\d\.\d{1,3}",
        min_val=0.1,
        max_val=10.0,
    )
    if volt_str:
        telemetry["rv5_sv1_mv"] = float(volt_str)
    else:
        for lbl in tokens:
            if re.search(r"(?:R\(?V5\)?\s*[/\\]\s*S\(?V1\)?|S\(?V1\)?\s*[/\\]\s*R\(?V5\)?)", lbl["text"], re.IGNORECASE):
                for cand in tokens:
                    m_vp = re.search(r"\b(\d\.\d{1,3})\s*[/\\]\s*(\d\.\d{1,3})\b", cand["text"])
                    if m_vp and abs(cand["cy"] - lbl["cy"]) < 130 and abs(cand["cx"] - lbl["cx"]) < 750:
                        telemetry["rv5_sv1_mv"] = round(float(m_vp.group(1)) + float(m_vp.group(2)), 3)
                        break

    # 8. Minnesota Codes
    telemetry["minnesota_codes"] = list(dict.fromkeys(re.findall(r"\b\d-\d-\d(?:\([I,V1-6\s]+\))?", full_text)))

    # 9. Machine Diagnostic Statements
    diagnostic_patterns = [
        r"(?:Normal\s+Sinus\s+Rhythm|Sinus\s+Rhythm|Sinus\s+Bradycardia|Sinus\s+Tachycardia|Sinus\s+Arrhythmia)",
        r"(?:Atrial\s+Fibrillation|Atrial\s+Flutter|Supraventricular\s+Tachycardia|Junctional\s+Rhythm)",
        r"(?:Normal\s+ECG|Within\s+Normal\s+Limits|Borderline\s+ECG|Abnormal\s+ECG|Unconfirmed\s+Report|Report\s+Confirmed)",
        r"(?:Short\s+PR(?:\s+interval)?|Prolonged\s+PR|First\s+Degree\s+AV\s+Block|AV\s+Block)",
        r"(?:Left\s+Axis\s+Deviation|Right\s+Axis\s+Deviation|Rightward\s+axis|Leftward\s+axis)",
        r"(?:Right\s+bundle\s+branch\s+block|Left\s+bundle\s+branch\s+block|Incomplete\s+RBBB|Incomplete\s+LBBB|Intraventricular\s+conduction\s+delay)",
        r"(?:Left\s+ventricular\s+hypertrophy|Right\s+ventricular\s+hypertrophy|Left\s+atrial\s+enlargement|Low\s+voltage|Ventricular\s+bigeminy|Premature\s+Ventricular\s+Contraction)",
        r"(?:Minimal\s+ST\s+elevation|ST\s+elevation|ST\s+depression|Anterior\s+infarct|Inferior\s+infarct|Lateral\s+infarct|Acute\s+MI|Myocardial\s+infarction|Ischemia|T\s+wave\s+abnormality|Early\s+repol\w*)",
        r"(?:Prolonged\s+QTc?|Borderline\s+QTc?|Cardiac\s+electric\s+axis\s+normal)",
    ]
    for pat in diagnostic_patterns:
        for match in re.findall(pat, full_text, re.IGNORECASE):
            cleaned_diag = re.sub(r"\s+", " ", match).strip()
            if cleaned_diag.lower() not in [d.lower() for d in telemetry["machine_impression"]]:
                telemetry["machine_impression"].append(cleaned_diag)

    if all(v is None for v in [telemetry["heart_rate_bpm"], telemetry["pr_ms"], telemetry["qrs_ms"], telemetry["qtc_ms"]]):
        telemetry["header_status"] = "NO_PRINTED_HEADER (Use Waveform Signal Fallback)"

    return telemetry
