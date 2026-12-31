import os
import cv2
import torch
import torch.nn as nn
import timm
import streamlit as st
import numpy as np
from scipy.signal import find_peaks, medfilt

DIAGNOSTIC_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP", "ARR"]
DEFAULT_WEIGHTS_PATH = "models/ecg_classifier_convnext.pt"


def extract_1d_trace(lead_crop_bgr):
    """
    Removes colored stamp ink, printed lead label, and left-edge calibration pulse,
    then extracts a smooth, gap-interpolated 1D ECG waveform signal.
    """
    hsv = cv2.cvtColor(lead_crop_bgr, cv2.COLOR_BGR2HSV)
    stamp_mask = cv2.inRange(hsv, np.array([85, 45, 30]), np.array([175, 255, 255]))
    clean_crop = cv2.inpaint(lead_crop_bgr, stamp_mask, 3, cv2.INPAINT_TELEA)

    gray = cv2.cvtColor(clean_crop, cv2.COLOR_BGR2GRAY)
    blur_bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=15, sigmaY=15)
    diff = np.clip(blur_bg.astype(np.float32) - gray.astype(np.float32), 0, 255)
    thresh = max(35.0, float(np.percentile(diff, 92)) * 0.45)
    inv = np.where(diff >= thresh, diff, 0.0)

    h, w = inv.shape
    trim_x = max(1, int(0.07 * w))
    inv = inv[:, trim_x:]
    h, w = inv.shape

    y_indices = np.arange(h, dtype=np.float32).reshape(-1, 1)
    col_sums = np.sum(inv, axis=0)
    valid_cols = col_sums > 0

    trace_y = np.full(w, np.nan, dtype=np.float32)
    trace_y[valid_cols] = np.sum(inv[:, valid_cols] * y_indices, axis=0) / col_sums[valid_cols]

    if np.any(valid_cols):
        xs = np.arange(w)
        trace_y = np.interp(xs, xs[valid_cols], trace_y[valid_cols])
    else:
        trace_y = np.full(w, h / 2.0, dtype=np.float32)

    sig = h - trace_y
    if len(sig) >= 5:
        sig = medfilt(sig, kernel_size=3)
    return sig


def _detrend_baseline(sig, px_per_sec):
    """Removes slow baseline wander using a ~0.55s median filter."""
    k = int(round(0.55 * px_per_sec))
    if k % 2 == 0:
        k += 1
    k = max(5, min(k, len(sig) - (1 if len(sig) % 2 == 0 else 0)))
    if k >= 5 and len(sig) > k:
        return sig - medfilt(sig, kernel_size=k)
    return sig - float(np.median(sig))


def _delineate_intervals(sig, px_per_sec):
    """
    Computes HR (bpm), PR (ms), QRS (ms), QT (ms), and QTc (ms, Bazett)
    using absolute-amplitude QRS detection (catches both upright R and deep S waves).
    """
    sig_centered = _detrend_baseline(sig, px_per_sec)

    p98 = float(np.percentile(np.abs(sig_centered), 98)) + 1e-6
    sig_norm = np.abs(sig_centered) / p98

    min_rr_px = max(5, int(0.42 * px_per_sec))
    r_peaks, _ = find_peaks(sig_norm, height=0.62, prominence=0.55, distance=min_rr_px)

    if len(r_peaks) < 2:
        return None

    rr_sec = np.diff(r_peaks) / px_per_sec
    valid_rr = rr_sec[(rr_sec >= 0.40) & (rr_sec <= 2.00)]
    if len(valid_rr) == 0:
        valid_rr = rr_sec

    raw_med_rr = float(np.median(valid_rr))
    consistent_rr = valid_rr[(valid_rr >= 0.70 * raw_med_rr) & (valid_rr <= 1.30 * raw_med_rr)]
    mean_rr_sec = float(np.median(consistent_rr)) if len(consistent_rr) > 0 else raw_med_rr
    rr_cv = float(np.std(consistent_rr) / (mean_rr_sec + 1e-6)) if len(consistent_rr) > 1 else 0.5
    hr_bpm = int(round(60.0 / mean_rr_sec)) if mean_rr_sec > 0 else None

    noise_floor = float(np.percentile(np.abs(sig_centered), 40))
    pr_list, qrs_list, qt_list = [], [], []

    for r_pk in r_peaks:
        q_search_start = max(0, r_pk - int(0.065 * px_per_sec))
        s_search_end = min(len(sig_centered) - 1, r_pk + int(0.075 * px_per_sec))
        if r_pk - q_search_start < 2 or s_search_end - r_pk < 2:
            continue

        pre_r = np.abs(sig_centered[q_search_start:r_pk])
        q_idx = q_search_start + int(np.argmin(pre_r))

        post_r = np.abs(sig_centered[r_pk:s_search_end])
        s_idx = r_pk + int(np.argmin(post_r))

        qrs_ms = ((s_idx - q_idx) / px_per_sec) * 1000.0
        if 55.0 <= qrs_ms <= 180.0:
            qrs_list.append(qrs_ms)

        p_win_start = max(0, q_idx - int(0.21 * px_per_sec))
        p_win_end = max(0, q_idx - int(0.03 * px_per_sec))
        if p_win_end - p_win_start >= 4:
            p_seg = sig_centered[p_win_start:p_win_end]
            p_peak_rel = int(np.argmax(p_seg))
            if p_seg[p_peak_rel] > max(noise_floor * 1.2, 0.06 * p98):
                p_peak_idx = p_win_start + p_peak_rel
                walk_start = max(0, p_peak_idx - int(0.06 * px_per_sec))
                pre_p = np.abs(sig_centered[walk_start:p_peak_idx + 1])
                p_onset = walk_start + int(np.argmin(pre_p))
                pr_ms = ((q_idx - p_onset) / px_per_sec) * 1000.0
                if 85.0 <= pr_ms <= 260.0:
                    pr_list.append(pr_ms)

        max_qt_sec = min(0.48, 0.62 * mean_rr_sec)
        t_win_start = min(len(sig_centered) - 1, s_idx + int(0.05 * px_per_sec))
        t_win_end = min(len(sig_centered) - 1, q_idx + int(max_qt_sec * px_per_sec))
        if t_win_end - t_win_start >= 5:
            t_seg = np.abs(sig_centered[t_win_start:t_win_end])
            t_peak_rel = int(np.argmax(t_seg))
            t_peak_idx = t_win_start + t_peak_rel
            post_t = t_seg[t_peak_rel:]
            if len(post_t) >= 2:
                t_end_idx = t_peak_idx + int(np.argmin(post_t))
                qt_ms = ((t_end_idx - q_idx) / px_per_sec) * 1000.0
                if 260.0 <= qt_ms <= 560.0:
                    qt_list.append(qt_ms)

    pr_ms_val = int(round(np.median(pr_list))) if pr_list else None
    qrs_ms_val = int(round(np.median(qrs_list))) if qrs_list else None
    qt_ms_val = int(round(np.median(qt_list))) if qt_list else None
    qtc_ms_val = int(round(qt_ms_val / np.sqrt(mean_rr_sec))) if (qt_ms_val and mean_rr_sec > 0) else None

    return {
        "hr_bpm": hr_bpm,
        "pr_ms": pr_ms_val,
        "qrs_ms": qrs_ms_val,
        "qt_ms": qt_ms_val,
        "qtc_ms": qtc_ms_val,
        "rr_cv": rr_cv,
    }


def _infer_lead_duration_sec(lead_name, cropped_leads, speed_scale):
    """
    Infers physical duration (seconds) of any lead crop across all hospital layouts
    (4x3 -> 2.5s, 6x2 -> 5.0s, 12x1 / Rhythm_Strip -> 10.0s) from box width ratios.
    """
    if lead_name == "Rhythm_Strip":
        return 10.0 * speed_scale

    std_widths = [
        v["crop"].shape[1]
        for k, v in cropped_leads.items()
        if k != "Rhythm_Strip" and v["crop"].size > 0
    ]
    if not std_widths:
        return 2.5 * speed_scale

    med_w = float(np.median(std_widths))
    if "Rhythm_Strip" in cropped_leads and cropped_leads["Rhythm_Strip"]["crop"].size > 0:
        rhythm_w = float(cropped_leads["Rhythm_Strip"]["crop"].shape[1])
        ratio = med_w / max(1.0, rhythm_w)
        if ratio > 0.75:
            return 10.0 * speed_scale
        elif ratio > 0.38:
            return 5.0 * speed_scale
        return 2.5 * speed_scale

    med_h = float(np.median([
        v["crop"].shape[0]
        for k, v in cropped_leads.items()
        if k != "Rhythm_Strip" and v["crop"].size > 0
    ]))
    aspect = med_w / max(1.0, med_h)
    if aspect > 7.5:
        return 10.0 * speed_scale
    elif aspect > 4.2:
        return 5.0 * speed_scale
    return 2.5 * speed_scale


def compute_waveform_metrics(cropped_leads, paper_speed_mms=25, chest_gain_scale=1.0, dpi=300):
    """
    Computes calibrated Heart Rate, PR, QRS, QT, QTc, and per-lead ST deviations
    universally across 4x3, 6x2, 3x4, and 12x1 hospital PDF layouts.
    """
    speed_mms = float(paper_speed_mms) if paper_speed_mms else 25.0
    speed_scale = 25.0 / speed_mms

    metrics = {
        "computed_hr_bpm": None,
        "computed_pr_ms": None,
        "computed_qrs_ms": None,
        "computed_qt_ms": None,
        "computed_qtc_ms": None,
        "lead_st_deviations_mm": {},
        "lead_observations": []
    }

    best_intervals = None
    best_cv = float("inf")
    for candidate in ["Rhythm_Strip", "II", "V5", "I", "V2"]:
        if candidate in cropped_leads and cropped_leads[candidate]["crop"].size > 0:
            sig = extract_1d_trace(cropped_leads[candidate]["crop"])
            dur_sec = _infer_lead_duration_sec(candidate, cropped_leads, speed_scale)
            px_per_sec = len(sig) / max(0.5, dur_sec)
            intervals = _delineate_intervals(sig, px_per_sec)
            if intervals and intervals.get("hr_bpm"):
                if intervals["rr_cv"] < best_cv:
                    best_cv = intervals["rr_cv"]
                    best_intervals = intervals

    if best_intervals:
        metrics["computed_hr_bpm"] = best_intervals["hr_bpm"]
        metrics["computed_pr_ms"] = best_intervals["pr_ms"]
        metrics["computed_qrs_ms"] = best_intervals["qrs_ms"]
        metrics["computed_qt_ms"] = best_intervals["qt_ms"]
        metrics["computed_qtc_ms"] = best_intervals["qtc_ms"]

    for lead_name, item in cropped_leads.items():
        if lead_name == "Rhythm_Strip" or item["crop"].size == 0:
            continue
        sig = extract_1d_trace(item["crop"])
        dur_sec = _infer_lead_duration_sec(lead_name, cropped_leads, speed_scale)
        px_per_sec = len(sig) / max(0.5, dur_sec)
        px_per_mm = px_per_sec / speed_mms

        sig_centered = _detrend_baseline(sig, px_per_sec)
        gain_mult = chest_gain_scale if lead_name in {"V1", "V2", "V3", "V4", "V5", "V6"} else 1.0

        p98 = float(np.percentile(np.abs(sig_centered), 98)) + 1e-6
        r_peaks, _ = find_peaks(np.abs(sig_centered) / p98, height=0.62, prominence=0.55, distance=max(5, int(0.42 * px_per_sec)))

        st_shifts = []
        j_offset_px = max(2, int(0.06 * px_per_sec))
        for pk in r_peaks:
            if pk + j_offset_px < len(sig_centered):
                st_val_mm = (sig_centered[pk + j_offset_px] / (px_per_mm + 1e-6)) * gain_mult
                if -5.0 <= st_val_mm <= 5.0:
                    st_shifts.append(st_val_mm)

        if st_shifts:
            med_st = round(float(np.median(st_shifts)), 2)
            metrics["lead_st_deviations_mm"][lead_name] = med_st
            if med_st >= 1.0:
                metrics["lead_observations"].append(f"Lead {lead_name}: ST elevation (+{med_st} mm)")
            elif med_st <= -1.0:
                metrics["lead_observations"].append(f"Lead {lead_name}: ST depression ({med_st} mm)")

    return metrics


class ECGConvNeXtClassifier(nn.Module):
    def __init__(self, num_classes=len(DIAGNOSTIC_CLASSES), pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_tiny.in12k_ft_in1k",
            pretrained=pretrained,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.backbone(x)


@st.cache_resource
def _load_convnext_model(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGConvNeXtClassifier(num_classes=len(DIAGNOSTIC_CLASSES), pretrained=False).to(device)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Trained weights not found at {weights_path}")
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, device


def predict_ecg_class(canvas_4x3_bgr, weights_path=DEFAULT_WEIGHTS_PATH):
    if canvas_4x3_bgr is None:
        return {"primary_class": "UNKNOWN", "confidence": 0.0, "all_probabilities": {}}

    model, device = _load_convnext_model(weights_path)

    rgb = cv2.cvtColor(canvas_4x3_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (768, 512), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    prob_dict = {cls: round(float(p), 3) for cls, p in zip(DIAGNOSTIC_CLASSES, probs)}
    best_idx = int(np.argmax(probs))
    return {
        "primary_class": DIAGNOSTIC_CLASSES[best_idx],
        "confidence": prob_dict[DIAGNOSTIC_CLASSES[best_idx]],
        "all_probabilities": prob_dict,
    }


def draw_detected_leads_overlay(upright_bgr, cropped_leads):
    """
    Draws color-coded bounding boxes and lead labels + confidence scores
    on the upright 300 DPI ECG image as visual verification evidence.
    """
    vis = upright_bgr.copy()
    palette = {
        "I": (220, 80, 40), "II": (220, 80, 40), "III": (220, 80, 40),
        "aVR": (40, 140, 220), "aVL": (40, 140, 220), "aVF": (40, 140, 220),
        "V1": (40, 170, 70), "V2": (40, 170, 70), "V3": (40, 170, 70),
        "V4": (160, 60, 200), "V5": (160, 60, 200), "V6": (160, 60, 200),
        "Rhythm_Strip": (0, 120, 255),
    }
    for lead_name, info in cropped_leads.items():
        bbox = info.get("bbox") or info.get("box")
        if not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        color = palette.get(lead_name, (0, 165, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
        label = f"{lead_name} ({info.get('conf', 0):.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(vis, label, (x1 + 4, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def render_caliper_evidence_plot(cropped_leads, paper_speed_mms=25):
    """
    Renders an annotated 1D ECG waveform image showing detected R-peaks
    and J-point (ST) markers as visual measurement proof.
    """
    speed_mms = float(paper_speed_mms) if paper_speed_mms else 25.0
    speed_scale = 25.0 / speed_mms

    target_lead = next(
        (k for k in ["Rhythm_Strip", "II", "V5", "I"] if k in cropped_leads and cropped_leads[k]["crop"].size > 0),
        None
    )
    if target_lead is None:
        return None

    sig = extract_1d_trace(cropped_leads[target_lead]["crop"])
    dur_sec = _infer_lead_duration_sec(target_lead, cropped_leads, speed_scale)
    px_per_sec = len(sig) / max(0.5, dur_sec)
    sig_centered = _detrend_baseline(sig, px_per_sec)

    p98 = float(np.percentile(np.abs(sig_centered), 98)) + 1e-6
    r_peaks, _ = find_peaks(np.abs(sig_centered) / p98, height=0.62, prominence=0.55, distance=max(5, int(0.42 * px_per_sec)))

    W, H = 1000, 260
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    for gx in range(0, W, 20):
        cv2.line(canvas, (gx, 0), (gx, H), (235, 235, 250), 1)
    for gy in range(0, H, 20):
        cv2.line(canvas, (0, gy), (W, gy), (235, 235, 250), 1)

    xs = np.linspace(0, W - 1, len(sig_centered)).astype(np.int32)
    norm_y = (H // 2) - (sig_centered / (p98 * 1.35)) * (H * 0.40)
    ys = np.clip(norm_y, 10, H - 10).astype(np.int32)
    pts = np.column_stack((xs, ys)).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], isClosed=False, color=(30, 30, 30), thickness=2)

    for pk in r_peaks:
        px_x = int(pk * (W - 1) / max(1, len(sig_centered) - 1))
        px_y = ys[pk]
        cv2.circle(canvas, (px_x, px_y), 5, (0, 0, 220), -1)
        j_idx = min(len(sig_centered) - 1, pk + int(0.06 * px_per_sec))
        jx = int(j_idx * (W - 1) / max(1, len(sig_centered) - 1))
        cv2.circle(canvas, (jx, ys[j_idx]), 4, (220, 100, 0), -1)

    cv2.putText(
        canvas,
        f"1D Caliper Proof ({target_lead}, {dur_sec:.1f}s) | Red = R-peaks ({len(r_peaks)} beats) | Blue = J-point (ST)",
        (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 140), 2
    )
    return canvas
