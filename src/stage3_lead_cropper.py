# import os
# import re
# import cv2
# import torch
# import numpy as np
# from ultralytics import YOLO
# from src.ocr_helper import extract_ocr_results

# LEAD_ORDER = [
#     ["I", "aVR", "V1", "V4"],
#     ["II", "aVL", "V2", "V5"],
#     ["III", "aVF", "V3", "V6"]
# ]
# ALL_12_LEADS = {"I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"}

# # Exact + common OCR lookalike normalization for ECG lead labels
# OCR_LEAD_TOKENS = {
#     "i": "I", "l": "I", "|": "I",
#     "ii": "II", "ll": "II", "11": "II",
#     "iii": "III", "lll": "III", "111": "III",
#     "avr": "aVR", "avf": "aVF", "avl": "aVL",
#     "v1": "V1", "vi": "V1",
#     "v2": "V2", "v3": "V3", "v4": "V4", "v5": "V5", "v6": "V6",
# }

# def _match_lead_token(raw_text: str):
#     """Extracts a canonical lead name if the OCR token is a printed lead label."""
#     t = re.sub(r"[^a-zA-Z0-9|]", "", raw_text.strip()).lower()
#     if t in OCR_LEAD_TOKENS:
#         return OCR_LEAD_TOKENS[t]
#     # Handle merged tokens like 'i:' or 'v1-' already stripped above; check prefix if short
#     if len(t) <= 4 and t in OCR_LEAD_TOKENS:
#         return OCR_LEAD_TOKENS[t]
#     return None

# def _detect_leads_via_ocr_anchors(img):
#     """
#     Uses RapidOCR to find exact (x, y) positions of printed lead labels (I..V6),
#     then computes each lead's waveform bounding box using neighboring label spacing.
#     Works across 3x4, 6x2, and 12x1 hospital ECG layouts.
#     """
#     h, w = img.shape[:2]
#     ocr_items = extract_ocr_results(img)

#     anchors = []  # list of dict(lead, x1, y1, x2, y2, cx, cy, conf)
#     for box, text, conf in ocr_items:
#         lead = _match_lead_token(text)
#         if not lead:
#             continue
#         pts = np.array(box, dtype=np.int32)
#         x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
#         x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
#         cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

#         # Ignore top 8% (patient demographics) & very small noise
#         if cy < int(0.08 * h):
#             continue
#         # Single-character 'I' / 'l' can be noisy; require higher confidence or x-alignment later
#         if lead == "I" and conf < 0.65:
#             continue

#         anchors.append({
#             "lead": lead, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
#             "cx": cx, "cy": cy, "conf": conf
#         })

#     if len(anchors) < 4:
#         return {}

#     # Deduplicate same lead label by keeping the one best aligned with other lead x-columns
#     all_xs = [a["x1"] for a in anchors]
#     best_anchors = {}
#     for a in anchors:
#         lead = a["lead"]
#         # Count how many other anchors share a similar x-column (within 6% image width)
#         col_support = sum(1 for ox in all_xs if abs(ox - a["x1"]) < 0.06 * w)
#         score = col_support * 2.0 + a["conf"]
#         if lead not in best_anchors or score > best_anchors[lead]["score"]:
#             a["score"] = score
#             best_anchors[lead] = a

#     deduped = list(best_anchors.values())
#     if len(deduped) < 4:
#         return {}

#     # Determine column x-starts and row y-centers from detected anchors
#     sorted_xs = sorted([a["x1"] for a in deduped])
#     col_starts = []
#     for x in sorted_xs:
#         if not col_starts or abs(x - col_starts[-1]) > 0.12 * w:
#             col_starts.append(x)

#     sorted_ys = sorted([a["cy"] for a in deduped])
#     row_centers = []
#     for y in sorted_ys:
#         if not row_centers or abs(y - row_centers[-1]) > 0.045 * h:
#             row_centers.append(y)

#     # Estimate typical lead box width & height from column/row spacing
#     if len(col_starts) >= 2:
#         col_step = int(np.median(np.diff(col_starts)))
#     else:
#         col_step = int(0.23 * w)

#     if len(row_centers) >= 2:
#         row_step = int(np.median(np.diff(row_centers)))
#     else:
#         row_step = int(0.16 * h)

#     half_h = max(35, min(int(row_step * 0.52), int(0.12 * h)))
#     ocr_leads = {}

#     for a in deduped:
#         lead = a["lead"]
#         # Find next column x-start to the right of this anchor
#         right_cols = [cx for cx in col_starts if cx > a["x1"] + 0.08 * w]
#         box_x1 = max(0, a["x1"] - 6)
#         box_x2 = min(w, (right_cols[0] - 8) if right_cols else (box_x1 + col_step))
#         box_y1 = max(0, a["cy"] - half_h)
#         box_y2 = min(h, a["cy"] + half_h)

#         crop = img[box_y1:box_y2, box_x1:box_x2]
#         if crop.size > 0 and (box_x2 - box_x1) > 40:
#             ocr_leads[lead] = {
#                 "crop": crop,
#                 "conf": round(float(a["conf"]), 3),
#                 "box": (box_x1, box_y1, box_x2, box_y2),
#                 "source": "OCR_Anchor"
#             }

#     return ocr_leads

# def _fill_missing_leads_from_grid(img, cropped_leads):
#     """Interpolates any remaining missing boxes if >= 6 leads are positioned in a 4x3 grid."""
#     h, w = img.shape[:2]
#     row_y = {0: [], 1: [], 2: []}
#     col_x = {0: [], 1: [], 2: [], 3: []}

#     for r_idx, row_leads in enumerate(LEAD_ORDER):
#         for c_idx, lead in enumerate(row_leads):
#             if lead in cropped_leads:
#                 x1, y1, x2, y2 = cropped_leads[lead]["box"]
#                 row_y[r_idx].append((y1, y2))
#                 col_x[c_idx].append((x1, x2))

#     valid_rows = {r: (int(np.median([b[0] for b in boxes])), int(np.median([b[1] for b in boxes])))
#                   for r, boxes in row_y.items() if boxes}
#     valid_cols = {c: (int(np.median([b[0] for b in boxes])), int(np.median([b[1] for b in boxes])))
#                   for c, boxes in col_x.items() if boxes}

#     if len(valid_rows) < 2 or len(valid_cols) < 2:
#         return cropped_leads

#     if len(valid_rows) == 2:
#         missing_r = (set([0, 1, 2]) - set(valid_rows.keys())).pop()
#         r_keys = sorted(valid_rows.keys())
#         step_y = (valid_rows[r_keys[1]][0] - valid_rows[r_keys[0]][0]) / (r_keys[1] - r_keys[0])
#         box_h = int(np.mean([v[1] - v[0] for v in valid_rows.values()]))
#         est_y1 = int(np.clip(valid_rows[r_keys[0]][0] + (missing_r - r_keys[0]) * step_y, 0, h - 10))
#         valid_rows[missing_r] = (est_y1, min(h, est_y1 + box_h))

#     if len(valid_cols) == 3:
#         missing_c = (set([0, 1, 2, 3]) - set(valid_cols.keys())).pop()
#         c_keys = sorted(valid_cols.keys())
#         step_x = (valid_cols[c_keys[-1]][0] - valid_cols[c_keys[0]][0]) / (c_keys[-1] - c_keys[0])
#         box_w = int(np.mean([v[1] - v[0] for v in valid_cols.values()]))
#         est_x1 = int(np.clip(valid_cols[c_keys[0]][0] + (missing_c - c_keys[0]) * step_x, 0, w - 10))
#         valid_cols[missing_c] = (est_x1, min(w, est_x1 + box_w))

#     if len(valid_rows) == 3 and len(valid_cols) == 4:
#         for r_idx, row_leads in enumerate(LEAD_ORDER):
#             for c_idx, lead in enumerate(row_leads):
#                 if lead not in cropped_leads:
#                     x1, x2 = valid_cols[c_idx]
#                     y1, y2 = valid_rows[r_idx]
#                     crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
#                     if crop.size > 0:
#                         cropped_leads[lead] = {
#                             "crop": crop,
#                             "conf": 0.20,
#                             "box": (x1, y1, x2, y2),
#                             "source": "Grid_Interpolated"
#                         }
#     return cropped_leads

# def crop_and_assemble_grid(clean_gray_path, yolo_weights="models/yolo_ecg_leads/weights/best.pt"):
#     """
#     Hybrid Lead Detector:
#     1. Detects exact printed lead labels (I..V6) via RapidOCR anchors.
#     2. Fuses/verifies detections with YOLOv8n (best.pt).
#     3. Fills any remaining missing lead cells via geometric alignment.
#     """
#     img = cv2.imread(clean_gray_path)
#     if img is None:
#         return None, {}, []

#     # Step 1: OCR Printed Lead Label Anchors
#     cropped_leads = _detect_leads_via_ocr_anchors(img)

#     # Step 2: YOLOv8n Visual Lead Detector
#     if os.path.exists(yolo_weights):
#         model = YOLO(yolo_weights)
#         results = model.predict(img, imgsz=640, conf=0.18, iou=0.45, half=True, verbose=False)[0]
#         for box in results.boxes:
#             cls_id = int(box.cls[0].item())
#             conf = float(box.conf[0].item())
#             lead_name = model.names.get(cls_id, "Unknown")
#             x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
#             crop = img[max(0, y1):y2, max(0, x1):x2]
#             if crop.size == 0:
#                 continue

#             # Add if OCR missed it, or keep YOLO box if high confidence
#             if lead_name not in cropped_leads or conf > 0.55:
#                 cropped_leads[lead_name] = {
#                     "crop": crop,
#                     "conf": round(conf, 3),
#                     "box": (x1, y1, x2, y2),
#                     "source": "YOLOv8n"
#                 }
#         del model
#         torch.cuda.empty_cache()

#     # Step 3: Fill any missed grid slot geometrically
#     cropped_leads = _fill_missing_leads_from_grid(img, cropped_leads)

#     raw_boxes = [v["box"] for v in cropped_leads.values()]

#     # Assemble standardized 768x512 (4x3 anatomical grid)
#     cell_w, cell_h = 192, 170
#     canvas = np.ones((cell_h * 3, cell_w * 4, 3), dtype=np.uint8) * 255

#     for r_idx, row_leads in enumerate(LEAD_ORDER):
#         for c_idx, lead in enumerate(row_leads):
#             if lead in cropped_leads and cropped_leads[lead]["crop"].size > 0:
#                 resized = cv2.resize(cropped_leads[lead]["crop"], (cell_w, cell_h))
#                 y_start, y_end = r_idx * cell_h, (r_idx + 1) * cell_h
#                 x_start, x_end = c_idx * cell_w, (c_idx + 1) * cell_w
#                 canvas[y_start:y_end, x_start:x_end] = resized

#     return canvas, cropped_leads, raw_boxes


import os
import re
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from src.ocr_helper import extract_ocr_results
from src.stage2_preprocess import remove_stamps_and_thumbprints, normalize_shadows_and_grid

LEAD_ORDER = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"]
]
ALL_12_LEADS = {"I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"}

OCR_LEAD_TOKENS = {
    "i": "I", "l": "I", "|": "I",
    "ii": "II", "ll": "II", "11": "II",
    "iii": "III", "lll": "III", "111": "III",
    "avr": "aVR", "avf": "aVF", "avl": "aVL",
    "v1": "V1", "vi": "V1",
    "v2": "V2", "v3": "V3", "v4": "V4", "v5": "V5", "v6": "V6",
}


def _match_lead_token(raw_text: str):
    t = re.sub(r"[^a-zA-Z0-9|]", "", raw_text.strip()).lower()
    if t in OCR_LEAD_TOKENS:
        return OCR_LEAD_TOKENS[t]
    return None


def _detect_leads_via_ocr_anchors(img):
    h, w = img.shape[:2]
    ocr_items = extract_ocr_results(img)

    anchors = []
    for box, text, conf in ocr_items:
        lead = _match_lead_token(text)
        if not lead:
            continue
        pts = np.array(box, dtype=np.int32)
        x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if cy < int(0.08 * h):
            continue
        if lead == "I" and conf < 0.65:
            continue

        anchors.append({
            "lead": lead, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "cx": cx, "cy": cy, "conf": conf
        })

    if len(anchors) < 4:
        return {}

    all_xs = [a["x1"] for a in anchors]
    best_anchors = {}
    for a in anchors:
        lead = a["lead"]
        col_support = sum(1 for ox in all_xs if abs(ox - a["x1"]) < 0.06 * w)
        score = col_support * 2.0 + a["conf"]
        if lead not in best_anchors or score > best_anchors[lead]["score"]:
            a["score"] = score
            best_anchors[lead] = a

    deduped = list(best_anchors.values())
    if len(deduped) < 4:
        return {}

    sorted_xs = sorted([a["x1"] for a in deduped])
    col_starts = []
    for x in sorted_xs:
        if not col_starts or abs(x - col_starts[-1]) > 0.12 * w:
            col_starts.append(x)

    sorted_ys = sorted([a["cy"] for a in deduped])
    row_centers = []
    for y in sorted_ys:
        if not row_centers or abs(y - row_centers[-1]) > 0.045 * h:
            row_centers.append(y)

    col_step = int(np.median(np.diff(col_starts))) if len(col_starts) >= 2 else int(0.23 * w)
    row_step = int(np.median(np.diff(row_centers))) if len(row_centers) >= 2 else int(0.16 * h)

    half_h = max(35, min(int(row_step * 0.52), int(0.12 * h)))
    ocr_leads = {}

    for a in deduped:
        lead = a["lead"]
        right_cols = [cx for cx in col_starts if cx > a["x1"] + 0.08 * w]
        box_x1 = max(0, a["x1"] - 6)
        box_x2 = min(w, (right_cols[0] - 8) if right_cols else (box_x1 + col_step))
        box_y1 = max(0, a["cy"] - half_h)
        box_y2 = min(h, a["cy"] + half_h)

        crop = img[box_y1:box_y2, box_x1:box_x2]
        if crop.size > 0 and (box_x2 - box_x1) > 40:
            ocr_leads[lead] = {
                "crop": crop,
                "conf": round(float(a["conf"]), 3),
                "box": (box_x1, box_y1, box_x2, box_y2),
                "source": "OCR_Anchor"
            }

    return ocr_leads


def _fill_missing_leads_from_grid(img, cropped_leads):
    h, w = img.shape[:2]
    row_y = {0: [], 1: [], 2: []}
    col_x = {0: [], 1: [], 2: [], 3: []}

    for r_idx, row_leads in enumerate(LEAD_ORDER):
        for c_idx, lead in enumerate(row_leads):
            if lead in cropped_leads:
                x1, y1, x2, y2 = cropped_leads[lead]["box"]
                row_y[r_idx].append((y1, y2))
                col_x[c_idx].append((x1, x2))

    valid_rows = {r: (int(np.median([b[0] for b in boxes])), int(np.median([b[1] for b in boxes])))
                  for r, boxes in row_y.items() if boxes}
    valid_cols = {c: (int(np.median([b[0] for b in boxes])), int(np.median([b[1] for b in boxes])))
                  for c, boxes in col_x.items() if boxes}

    if len(valid_rows) < 2 or len(valid_cols) < 2:
        return cropped_leads

    if len(valid_rows) == 2:
        missing_r = (set([0, 1, 2]) - set(valid_rows.keys())).pop()
        r_keys = sorted(valid_rows.keys())
        step_y = (valid_rows[r_keys[1]][0] - valid_rows[r_keys[0]][0]) / (r_keys[1] - r_keys[0])
        box_h = int(np.mean([v[1] - v[0] for v in valid_rows.values()]))
        est_y1 = int(np.clip(valid_rows[r_keys[0]][0] + (missing_r - r_keys[0]) * step_y, 0, h - 10))
        valid_rows[missing_r] = (est_y1, min(h, est_y1 + box_h))

    if len(valid_cols) == 3:
        missing_c = (set([0, 1, 2, 3]) - set(valid_cols.keys())).pop()
        c_keys = sorted(valid_cols.keys())
        step_x = (valid_cols[c_keys[-1]][0] - valid_cols[c_keys[0]][0]) / (c_keys[-1] - c_keys[0])
        box_w = int(np.mean([v[1] - v[0] for v in valid_cols.values()]))
        est_x1 = int(np.clip(valid_cols[c_keys[0]][0] + (missing_c - c_keys[0]) * step_x, 0, w - 10))
        valid_cols[missing_c] = (est_x1, min(w, est_x1 + box_w))

    if len(valid_rows) == 3 and len(valid_cols) == 4:
        for r_idx, row_leads in enumerate(LEAD_ORDER):
            for c_idx, lead in enumerate(row_leads):
                if lead not in cropped_leads:
                    x1, x2 = valid_cols[c_idx]
                    y1, y2 = valid_rows[r_idx]
                    crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                    if crop.size > 0:
                        cropped_leads[lead] = {
                            "crop": crop,
                            "conf": 0.20,
                            "box": (x1, y1, x2, y2),
                            "source": "Grid_Interpolated"
                        }
    return cropped_leads


def _clean_lead_for_classifier(crop_bgr, cell_w=192, cell_h=170):
    """
    Removes stamps and colored millimeter grids from a real hospital lead crop,
    producing a clean white-background + crisp black-trace cell matching ptbxl_generator.py.
    """
    no_stamp = remove_stamps_and_thumbprints(crop_bgr)
    clean_gray = normalize_shadows_and_grid(no_stamp)
    # Suppress residual faint grid dots (< 195 stays black trace, >= 195 snaps to crisp white)
    clean_gray = np.where(clean_gray < 195, np.clip(clean_gray * 0.65, 0, 255), 255).astype(np.uint8)
    resized = cv2.resize(clean_gray, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)


def crop_and_assemble_grid(clean_gray_path, yolo_weights="models/yolo_ecg_leads/weights/best.pt"):
    img = cv2.imread(clean_gray_path)
    if img is None:
        return None, {}, []

    cropped_leads = _detect_leads_via_ocr_anchors(img)

    if os.path.exists(yolo_weights):
        model = YOLO(yolo_weights)
        results = model.predict(img, imgsz=640, conf=0.18, iou=0.45, half=True, verbose=False)[0]
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            lead_name = model.names.get(cls_id, "Unknown")
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue

            if lead_name not in cropped_leads or conf > 0.55:
                cropped_leads[lead_name] = {
                    "crop": crop,
                    "conf": round(conf, 3),
                    "box": (x1, y1, x2, y2),
                    "source": "YOLOv8n"
                }
        del model
        torch.cuda.empty_cache()

    cropped_leads = _fill_missing_leads_from_grid(img, cropped_leads)

    raw_boxes = [v["box"] for v in cropped_leads.values()]

    # Assemble standardized 768x512 (4x3 anatomical grid) matching ptbxl_generator.py style
    cell_w, cell_h = 192, 170
    canvas = np.ones((cell_h * 3, cell_w * 4, 3), dtype=np.uint8) * 255

    for r_idx, row_leads in enumerate(LEAD_ORDER):
        for c_idx, lead in enumerate(row_leads):
            if lead in cropped_leads and cropped_leads[lead]["crop"].size > 0:
                clean_cell = _clean_lead_for_classifier(cropped_leads[lead]["crop"], cell_w, cell_h)
                y_start, y_end = r_idx * cell_h, (r_idx + 1) * cell_h
                x_start, x_end = c_idx * cell_w, (c_idx + 1) * cell_w
                canvas[y_start:y_end, x_start:x_end] = clean_cell
                cv2.rectangle(canvas, (x_start, y_start), (x_end, y_end), (180, 180, 180), 1)
                cv2.putText(canvas, lead, (x_start + 6, y_start + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    return canvas, cropped_leads, raw_boxes
