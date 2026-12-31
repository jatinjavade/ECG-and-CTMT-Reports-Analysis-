import cv2
import numpy as np

from src.lead_detect import detect_leads, load_model
from src.ocr_helper import shared_ocr
from src.stage2_preprocess import remove_stamps_and_thumbprints, normalize_shadows_and_grid

LEAD_ORDER = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]


def _clean_lead_for_classifier(crop_bgr, cell_w=192, cell_h=170):
    no_stamp = remove_stamps_and_thumbprints(crop_bgr)
    clean_gray = normalize_shadows_and_grid(no_stamp)
    clean_gray = np.where(clean_gray < 195, np.clip(clean_gray * 0.65, 0, 255), 255).astype(np.uint8)
    resized = cv2.resize(clean_gray, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)


def crop_and_assemble_grid(clean_gray_path, yolo_weights="models/yolo_ecg_leads/weights/best.pt"):
    img = cv2.imread(clean_gray_path)
    if img is None:
        return None, {}, []

    cropped_leads = {}
    for name, d in detect_leads(img, load_model(yolo_weights), shared_ocr).items():
        x1, y1, x2, y2 = d["box"]
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size:
            cropped_leads[name] = {"crop": crop, "box": (x1, y1, x2, y2), "conf": round(d["conf"], 3),
                                   "source": d["status"], "status": d["status"]}
    if not cropped_leads:
        return None, {}, []
    raw_boxes = [v["box"] for v in cropped_leads.values()]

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

    if "Rhythm_Strip" in cropped_leads and cropped_leads["Rhythm_Strip"]["crop"].size > 0:
        r_h = 220
        r_clean = _clean_lead_for_classifier(cropped_leads["Rhythm_Strip"]["crop"], cell_w * 4, r_h)
        cv2.rectangle(r_clean, (0, 0), (cell_w * 4 - 1, r_h - 1), (180, 180, 180), 1)
        cv2.putText(r_clean, "Rhythm_Strip (II)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1)
        canvas = np.vstack([canvas, r_clean])

    return canvas, cropped_leads, raw_boxes
