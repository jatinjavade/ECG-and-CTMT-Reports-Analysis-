import cv2
import numpy as np
from src.ocr_helper import extract_ocr_results

ECG_KEYWORDS = {
    "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6",
    "mm/s", "mm/sec", "mm/mv", "bpm", "qrs", "qtc", "sinus", "rhythm"
}

FORM_EXCLUSION_PHRASES = {
    "instructions to the cardiologist",
    "life to be assured",
    "medical examiner",
    "video mer",
    "biochemistry",
    "haematology",
    "urine routine"
}

def is_blank_page(gray_img, std_threshold=12.0):
    return float(np.std(gray_img)) < std_threshold

def has_ecg_grid_or_waveform(bgr_img):
    """Checks for colored ECG grid ink or dense high-frequency grid lines."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    # Pink/Red/Orange grid ink (Hue 0-25 or 160-180)
    red_mask1 = cv2.inRange(hsv, np.array([0, 20, 80]), np.array([25, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([160, 20, 80]), np.array([180, 255, 255]))
    grid_color_ratio = np.mean((red_mask1 > 0) | (red_mask2 > 0))

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    edge_density = np.mean(edges > 0)

    return (grid_color_ratio > 0.04) or (edge_density > 0.06)

def is_ecg_page(bgr_img):
    h, w = bgr_img.shape[:2]
    scale = 1200.0 / max(h, w)
    small_img = cv2.resize(bgr_img, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr_img

    items = extract_ocr_results(small_img)
    detected_tokens = [txt.lower().strip() for _, txt, _ in items]
    full_text = " ".join(detected_tokens)

    # Immediately reject insurance declaration forms & lab pages
    for bad_phrase in FORM_EXCLUSION_PHRASES:
        if bad_phrase in full_text:
            return False, f"EXCLUDED_FORM ({bad_phrase})"

    matched_keywords = sum(1 for kw in ECG_KEYWORDS if kw in full_text)
    has_grid = has_ecg_grid_or_waveform(small_img)

    if matched_keywords >= 3 and has_grid:
        return True, f"ECG_VERIFIED (keywords={matched_keywords})"

    if has_grid and matched_keywords >= 1:
        return True, "GRID_AND_TOKEN_MATCH"

    return False, f"NON_ECG (matched={matched_keywords})"
