"""Page rotation: the upright direction is where the lead model finds the most leads."""
import cv2
import numpy as np

from src.lead_detect import load_model, orientation_from_model

_CODES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def deskew_by_grid(bgr, max_tilt=10.0):
    """Removes a small tilt using long straight lines (grid and paper edges)."""
    h, w = bgr.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 100, minLineLength=w // 8, maxLineGap=10)
    if lines is None:
        return bgr
    angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in lines.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) <= max_tilt]
    if not angles or abs(np.median(angles)) < 0.3:
        return bgr
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(np.median(angles)), 1.0)
    return cv2.warpAffine(bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def auto_rotate_upright(bgr):
    """Returns (image, clockwise angle). Angle is None when unsure: stop processing that page."""
    scores = orientation_from_model(bgr, load_model())
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[first] < 3.0 or scores[first] < 1.1 * scores[second]:
        return bgr, None
    img = bgr if first == 0 else cv2.rotate(bgr, _CODES[first])
    return deskew_by_grid(img), first
