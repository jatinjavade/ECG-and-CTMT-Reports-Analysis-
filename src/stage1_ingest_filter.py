import os
import re
import cv2
import numpy as np
import timm
import torch
from src.ocr_helper import extract_ocr_results

_STAGE1_WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "stage1_ecg_classifier.pt")
_STAGE1_CACHE = None


def _get_stage1_model():
    global _STAGE1_CACHE
    if _STAGE1_CACHE is not None:
        return _STAGE1_CACHE
    if not os.path.exists(_STAGE1_WEIGHTS):
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=1).to(device)
    model.load_state_dict(torch.load(_STAGE1_WEIGHTS, map_location=device), strict=True)
    model.eval()
    _STAGE1_CACHE = (model, device)
    return _STAGE1_CACHE

ECG_KEYWORDS = {
    "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6",
    "mm/s", "mm/sec", "mm/mv", "bpm", "qrs", "qtc", "sinus", "rhythm",
    "ecg", "ekg", "12-lead", "qt", "pr",
}

FORM_EXCLUSION_PHRASES = {
    "instructions to the cardiologist",
    "life to be assured",
    "medical examiner",
    "video mer",
    "biochemistry",
    "haematology",
    "urine routine",
    "lab report",
    "urine analysis",
    "microscopic examination",
    "aadhaar",
    "uidai",
    "government of india",
}

CTMT_EXCLUSION_PHRASES = {
    "bruce",
    "treadmill",
    "ctmt",
    "stress test",
    "stresstest",
    "mets",
    "mphr",
    "ex time",
    "current raw rhythm",
    "comparision",
    "target hr",
    "max predicted hr",
    "exercise time",
    "peak exercise",
    "post exercise",
    "post-exercise",
    "60ms post j",
    "modified bruce",
    "duke score",
    "ergometry",
}

CTMT_REGEX_PATTERNS = [
    r"\bstage[\s\-]*(?:[1-6]|i{1,3}|iv|v)\b",
    r"\b(?:tmt|t\.m\.t)\b",
    r"\bgrade\s*[:\-]?\s*\d",
    r"\b\d+(?:\.\d+)?\s*mph\b",
    r"\brecovery\s*[:\-(]",
]

CTMT_TABULAR_KEYWORDS = {
    "protocol", "speed", "grade", "duration", "stage", "mets", "mphr", "rpp", "workload"
}


def is_blank_page(gray_img, std_threshold=12.0):
    return float(np.std(gray_img)) < std_threshold


def has_ecg_grid_or_waveform(bgr_img):
    """Checks for colored ECG grid ink or dense high-frequency grid/waveform lines."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    # Pink/Red/Orange grid ink (Hue 0-25 or 160-180)
    red_mask1 = cv2.inRange(hsv, np.array([0, 20, 80]), np.array([25, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([160, 20, 80]), np.array([180, 255, 255]))
    grid_color_ratio = np.mean((red_mask1 > 0) | (red_mask2 > 0))

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    edge_density = np.mean(edges > 0)

    return (grid_color_ratio > 0.04) or (edge_density > 0.035)


def is_ecg_page(bgr_img):
    # Fast, orientation-independent MobileNetV3-Small Stage 1 classifier
    loaded = _get_stage1_model()
    if loaded is not None:
        model, device = loaded
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        with torch.no_grad():
            prob = float(torch.sigmoid(model((tensor - mean) / std)).item())
        h_s, w_s = bgr_img.shape[:2]
        sc = 1000.0 / max(h_s, w_s)
        sm = cv2.resize(bgr_img, (int(w_s * sc), int(h_s * sc))) if sc < 1.0 else bgr_img
        ocr_txt = " ".join(t.lower().strip() for _, t, _ in extract_ocr_results(sm))

        has_wave_or_grid = prob >= 0.35
        if has_wave_or_grid:
            for ctmt_kw in CTMT_EXCLUSION_PHRASES:
                if ctmt_kw in ocr_txt:
                    return False, f"EXCLUDED_CTMT ({ctmt_kw})"
            for pat in CTMT_REGEX_PATTERNS:
                if re.search(pat, ocr_txt):
                    return False, f"EXCLUDED_CTMT_PAT ({pat})"
            tab_hits = sum(1 for k in CTMT_TABULAR_KEYWORDS if re.search(rf"\b{k}\b", ocr_txt))
            if tab_hits >= 3:
                return False, f"EXCLUDED_CTMT_SUMMARY (tabular_hits={tab_hits})"

        if prob >= 0.5:
            for bad_kw in FORM_EXCLUSION_PHRASES:
                if bad_kw in ocr_txt:
                    return False, f"EXCLUDED_FORM ({bad_kw})"
            return True, f"STAGE1_CLS_ECG (prob={prob:.3f})"
        return False, f"STAGE1_CLS_NON_ECG (prob={prob:.3f})"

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

    # If 0-deg OCR found 0 keywords on a page with grid/edges, try 90/180/270-deg rotations
    if matched_keywords == 0 and has_grid:
        for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            rot_img = cv2.rotate(small_img, rot_code)
            rot_items = extract_ocr_results(rot_img)
            rot_text = " ".join(txt.lower().strip() for _, txt, _ in rot_items)
            for bad_phrase in FORM_EXCLUSION_PHRASES:
                if bad_phrase in rot_text:
                    return False, f"EXCLUDED_FORM ({bad_phrase})"
            matched_keywords = sum(1 for kw in ECG_KEYWORDS if kw in rot_text)
            if matched_keywords >= 1:
                break

    hsv = cv2.cvtColor(small_img, cv2.COLOR_BGR2HSV)
    red_mask1 = cv2.inRange(hsv, np.array([0, 20, 80]), np.array([25, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([160, 20, 80]), np.array([180, 255, 255]))
    pink_ratio = float(np.mean((red_mask1 > 0) | (red_mask2 > 0)))

    if pink_ratio > 0.08:
        return True, f"STRONG_THERMAL_GRID (pink_ratio={pink_ratio:.2f})"

    if matched_keywords >= 3 and has_grid:
        return True, f"ECG_VERIFIED (keywords={matched_keywords})"

    if matched_keywords >= 4:
        return True, f"ECG_VERIFIED_TEXT (keywords={matched_keywords})"

    if has_grid and matched_keywords >= 1:
        return True, "GRID_AND_TOKEN_MATCH"

    return False, f"NON_ECG (matched={matched_keywords})"
