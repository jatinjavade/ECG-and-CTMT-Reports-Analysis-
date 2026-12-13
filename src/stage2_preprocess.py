# import os
# import cv2
# import numpy as np
# from paddleocr import PaddleOCR

# # ocr_orient = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=False)
# ocr_orient = PaddleOCR(use_textline_orientation=True, lang="en", device="cpu")


# def auto_rotate_upright(bgr_img):
#     """
#     Detects if an ECG scan is rotated 90° clockwise/counter-clockwise or 180° upside down
#     using text bounding-box aspect ratios and PaddleOCR's angle classifier.
#     """
#     h, w = bgr_img.shape[:2]
#     scale = 1000.0 / max(h, w)
#     small = cv2.resize(bgr_img, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr_img

#     result = ocr_orient.ocr(small, cls=True)
#     if not result or not result[0]:
#         return bgr_img, 0

#     vertical_boxes = 0
#     horizontal_boxes = 0
#     upside_down_votes = 0

#     for line in result[0]:
#         box = np.array(line[0], dtype=np.float32)
#         text, conf = line[1]
#         if conf < 0.6:
#             continue

#         box_w = np.linalg.norm(box[1] - box[0])
#         box_h = np.linalg.norm(box[2] - box[1])

#         if box_h > box_w * 1.4:
#             vertical_boxes += 1
#         elif box_w > box_h * 1.4:
#             horizontal_boxes += 1

#         # Check if top edge of text box is below bottom edge (upside-down text)
#         if box[0][1] > box[2][1]:
#             upside_down_votes += 1

#     # If majority of text boxes run vertically, rotate 90° counter-clockwise
#     if vertical_boxes > horizontal_boxes:
#         rotated = cv2.rotate(bgr_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
#         # Re-check if it ended up 180° inverted after the 90° turn
#         return rotated, 90

#     if upside_down_votes > (len(result[0]) * 0.4):
#         return cv2.rotate(bgr_img, cv2.ROTATE_180), 180

#     return bgr_img, 0

# def remove_stamps_and_thumbprints(bgr_img):
#     """
#     Masks out high-saturation blue/purple hospital stamps, doctor signatures,
#     and biometric thumbprints while preserving low-saturation black/gray ECG waveforms.
#     """
#     hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
#     # Blue/purple ink range in OpenCV HSV (H: 85-175, S: 45-255, V: 30-255)
#     stamp_mask = cv2.inRange(hsv, np.array([85, 45, 30]), np.array([175, 255, 255]))
#     stamp_mask = cv2.dilate(stamp_mask, np.ones((3, 3), np.uint8), iterations=1)
#     cleaned_bgr = cv2.inpaint(bgr_img, stamp_mask, 3, cv2.INPAINT_TELEA)
#     return cleaned_bgr

# def normalize_shadows_and_grid(cleaned_bgr):
#     """
#     1. Recovers faint traces on over-exposed thermal paper via Gamma correction.
#     2. Flattens mobile camera shadows & removes red/pink/orange grids via morphological division.
#     3. Boosts trace sharpness with CLAHE.
#     """
#     gray = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2GRAY)

#     # Gamma boost if image is washed-out / over-exposed
#     if np.percentile(gray, 5) > 205:
#         gamma = 2.2
#         inv_gamma = 1.0 / gamma
#         lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
#         gray = cv2.LUT(gray, lut)

#     # Estimate background illumination + colored grid lines
#     bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
#     norm = cv2.divide(gray, bg, scale=255)

#     # Enhance local contrast for crisp P, QRS, and T waves
#     clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#     enhanced = clahe.apply(norm)
#     return enhanced

# def run_preprocessing_pipeline(input_dir, output_clean_dir, output_color_upright_dir):
#     os.makedirs(output_clean_dir, exist_ok=True)
#     os.makedirs(output_color_upright_dir, exist_ok=True)

#     for fname in sorted(os.listdir(input_dir)):
#         if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
#             continue

#         img_path = os.path.join(input_dir, fname)
#         bgr = cv2.imread(img_path)
#         if bgr is None:
#             continue

#         # Step 1: Rotate upright
#         upright_bgr, angle = auto_rotate_upright(bgr)
#         # Save upright color copy (useful for OCR header reading before grid removal)
#         cv2.imwrite(os.path.join(output_color_upright_dir, fname), upright_bgr)

#         # Step 2: Erase purple stamps & thumbprints
#         no_stamp_bgr = remove_stamps_and_thumbprints(upright_bgr)

#         # Step 3: Normalize lighting, remove colored grid & boost waveform contrast
#         clean_waveform_gray = normalize_shadows_and_grid(no_stamp_bgr)
#         cv2.imwrite(os.path.join(output_clean_dir, fname), clean_waveform_gray)

#         print(f"[Preprocessed] {fname} | Rotated: {angle}°")

# if __name__ == "__main__":
#     run_preprocessing_pipeline(
#         input_dir="data/filtered_ecg_pages",
#         output_clean_dir="data/processed_pages/clean_waveforms",
#         output_color_upright_dir="data/processed_pages/upright_color"
#     )

import cv2
import numpy as np
from src.ocr_helper import extract_ocr_results

_ECG_ORIENT_KEYWORDS = {
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "HR", "PR", "QRS", "QT", "QTC", "BPM", "MM/S",
}


def _score_orientation(bgr_img) -> tuple[int, int]:
    h, w = bgr_img.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(bgr_img, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr_img
    items = extract_ocr_results(small)

    kw_hits = 0
    horiz = 0
    for box, text, conf in items:
        if conf < 0.5:
            continue
        box = np.array(box, dtype=np.float32)
        box_w = np.linalg.norm(box[1] - box[0])
        box_h = np.linalg.norm(box[2] - box[1])
        if box_w > box_h * 1.2:
            horiz += 1
        tokens = set(str(text).upper().replace(":", " ").split())
        if tokens & _ECG_ORIENT_KEYWORDS:
            kw_hits += 1
    return kw_hits, horiz


def auto_rotate_upright(bgr_img):
    # Fast path: check 0° first
    kw0, horiz0 = _score_orientation(bgr_img)
    if kw0 >= 3 and horiz0 >= 3:
        return bgr_img, 0

    candidates = [
        (0, bgr_img, (kw0, horiz0)),
        (90, cv2.rotate(bgr_img, cv2.ROTATE_90_CLOCKWISE), None),
        (180, cv2.rotate(bgr_img, cv2.ROTATE_180), None),
        (270, cv2.rotate(bgr_img, cv2.ROTATE_90_COUNTERCLOCKWISE), None),
    ]

    best_angle = 0
    best_img = bgr_img
    best_score = (kw0, horiz0)

    for angle, img, pre_score in candidates[1:]:
        score = pre_score if pre_score is not None else _score_orientation(img)
        if score > best_score:
            best_score = score
            best_angle = angle
            best_img = img

    return best_img, best_angle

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
