import os
import re
import shutil
import cv2
import numpy as np
import pytesseract
from src.ocr_helper import extract_ocr_results

if not shutil.which("tesseract"):
    for _cand in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if os.path.exists(_cand):
            pytesseract.pytesseract.tesseract_cmd = _cand
            break

_ECG_ORIENT_KEYWORDS = {
    "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6",
    "HR", "PR", "QRS", "QT", "QTC", "BPM", "MM/S", "MM/MV",
    "NAME", "AGE", "SEX", "DATE", "DR", "DIAGNOSTIC", "CENTRE", "HOSPITAL",
    "SINUS", "RHYTHM", "NORMAL", "DIAGNOSIS", "FEMALE", "MALE", "REPORT", "AXIS",
}

_LEAD_TOKENS = {"I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"}


def _preprocess_for_osd(bgr_img) -> np.ndarray:
    """Suppresses pink/red ECG grid via Red channel, applies CLAHE, and normalizes scale."""
    red_ch = bgr_img[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(red_ch)
    h, w = enhanced.shape[:2]
    max_dim = max(h, w)
    if max_dim < 1200:
        scale = 1200.0 / max_dim
        enhanced = cv2.resize(enhanced, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    elif max_dim > 2400:
        scale = 2400.0 / max_dim
        enhanced = cv2.resize(enhanced, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return enhanced


def _tesseract_osd_rotate(bgr_img):
    """Runs Tesseract --psm 0 (OSD) and returns clockwise rotation angle (0/90/180/270) if conf >= 1.5."""
    try:
        proc = _preprocess_for_osd(bgr_img)
        osd_out = pytesseract.image_to_osd(proc, config="--psm 0")
        rot_m = re.search(r"Rotate:\s*(\d+)", osd_out)
        conf_m = re.search(r"Orientation confidence:\s*(\d+\.?\d*)", osd_out)
        if rot_m and conf_m:
            rot = int(rot_m.group(1))
            conf = float(conf_m.group(1))
            if conf >= 1.5 and rot in (0, 90, 180, 270):
                return rot
    except Exception:
        pass
    return None


def _score_orientation(bgr_img) -> tuple[int, float, int, int]:
    h, w = bgr_img.shape[:2]
    scale = 1400.0 / max(h, w)
    small = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_img
    sh, _ = small.shape[:2]
    items = extract_ocr_results(small)

    kw_hits = 0
    word_score = 0.0
    horiz = 0
    vert = 0
    top_header_hits = 0
    for box, text, conf in items:
        if conf < 0.65:
            continue
        box = np.array(box, dtype=np.float32)
        dx = abs(float(box[1][0] - box[0][0]))
        dy = abs(float(box[1][1] - box[0][1]))
        span_x = float(np.max(box[:, 0]) - np.min(box[:, 0]))
        span_y = float(np.max(box[:, 1]) - np.min(box[:, 1]))
        cy_norm = float(np.mean(box[:, 1])) / max(1.0, float(sh))
        if span_y > span_x * 1.35 or dy > dx * 1.35:
            vert += 1
            continue
        if span_x > span_y * 1.15:
            horiz += 1
            alpha_words = re.findall(r"[A-Za-z]{4,}", str(text))
            for aw in alpha_words:
                word_score += float(conf) * min(len(aw), 12)
            tokens = set(re.split(r"[^A-Z0-9/]+", str(text).upper()))
            if tokens & _ECG_ORIENT_KEYWORDS:
                kw_hits += 1
                if cy_norm < 0.30 and (tokens & {"NAME", "PATIENT", "AGE", "SEX", "HR", "PR", "QRS", "QT", "QTC", "BPM", "DATE", "ID", "HOSPITAL", "CENTRE", "DIAGNOSTIC", "SINUS", "NORMAL"}):
                    top_header_hits += 1
    return kw_hits + top_header_hits * 3, round(word_score, 2), horiz, vert


def auto_rotate_upright(bgr_img):
    osd_rot = _tesseract_osd_rotate(bgr_img)
    if osd_rot is not None:
        if osd_rot == 90:
            im, ang = cv2.rotate(bgr_img, cv2.ROTATE_90_CLOCKWISE), 90
        elif osd_rot == 180:
            im, ang = cv2.rotate(bgr_img, cv2.ROTATE_180), 180
        elif osd_rot == 270:
            im, ang = cv2.rotate(bgr_img, cv2.ROTATE_90_COUNTERCLOCKWISE), 270
        else:
            im, ang = bgr_img, 0
        # Quick 0 vs 180 sanity check using RapidOCR + waveform/lead-order tie-breaker
        s_cur = _score_orientation(im)
        im_180 = cv2.rotate(im, cv2.ROTATE_180)
        s_180 = _score_orientation(im_180)
        if s_180[:2] > s_cur[:2] or (s_180[:2] == s_cur[:2] and s_180[2] > s_cur[2]):
            return im_180, (ang + 180) % 360
        if abs(s_180[0] - s_cur[0]) <= 3:
            # Lead-label vertical order tie-breaker: I/aVR/V1/V4 should sit above III/aVF/V3/V6
            ih, iw = im.shape[:2]
            sc = 1200.0 / max(ih, iw)
            sm = cv2.resize(im, (int(iw * sc), int(ih * sc))) if sc < 1.0 else im
            top_ys, bot_ys = [], []
            for box, txt, conf in extract_ocr_results(sm):
                if conf < 0.5:
                    continue
                cy = float(np.mean(np.array(box)[:, 1])) / max(1.0, sm.shape[0])
                toks = set(re.split(r"[^A-Z0-9]+", str(txt).upper()))
                if toks & {"I", "AVR", "V1", "V4"}:
                    top_ys.append(cy)
                if toks & {"III", "AVF", "V3", "V6"}:
                    bot_ys.append(cy)
            if top_ys and bot_ys and float(np.median(bot_ys)) < float(np.median(top_ys)):
                return im_180, (ang + 180) % 360
        return im, ang

    # RapidOCR fallback: test [0, 90, 180, 270] and pick highest horizontal-box & keyword score
    cands = [
        (bgr_img, 0),
        (cv2.rotate(bgr_img, cv2.ROTATE_90_CLOCKWISE), 90),
        (cv2.rotate(bgr_img, cv2.ROTATE_180), 180),
        (cv2.rotate(bgr_img, cv2.ROTATE_90_COUNTERCLOCKWISE), 270),
    ]
    best_im, best_ang, best_score = bgr_img, 0, (-1, -1.0, -1)
    for im, ang in cands:
        kw, ws, horiz, _ = _score_orientation(im)
        score = (horiz, kw, ws)
        if score > best_score:
            best_score = score
            best_im, best_ang = im, ang
    return best_im, best_ang


def remove_stamps_and_thumbprints(bgr_img):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    stamp_mask = cv2.inRange(hsv, np.array([85, 45, 30]), np.array([175, 255, 255]))
    stamp_mask = cv2.dilate(stamp_mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(bgr_img, stamp_mask, 3, cv2.INPAINT_TELEA)


def normalize_shadows_and_grid(cleaned_bgr):
    gray = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2GRAY)
    if np.percentile(gray, 5) > 205:
        inv_gamma = 1.0 / 2.2
        lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        gray = cv2.LUT(gray, lut)

    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    norm = cv2.divide(gray, bg, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)
