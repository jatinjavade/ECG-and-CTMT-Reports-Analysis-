import os
import sys
import json
import traceback
import cv2
import pymupdf
import numpy as np

from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.orient import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid
from src.stage4a_signal_model import (
    DIAGNOSTIC_CLASSES,
    compute_waveform_metrics,
    draw_detected_leads_overlay,
    predict_ecg_class,
    render_caliper_evidence_plot,
)
from src.stage4b_ocr_parser import parse_ecg_telemetry
from src.stage5_reconcile import reconcile_ecg_findings

DEBUG_DIR = "outputs/stage_debug"
THRESHOLDS_PATH = "models/optimal_thresholds.json"

def run_stage_by_stage(pdf_path):
    os.makedirs(DEBUG_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    print(f"\n{'='*80}\nSTAGE-BY-STAGE TRACE: {os.path.basename(pdf_path)}\n{'='*80}")

    # ---------------------------------------------------------
    # STAGE 0: PDF Page Extraction
    # ---------------------------------------------------------
    print("\n[STAGE 0] Extracting PDF pages at 300 DPI...")
    try:
        doc = pymupdf.open(pdf_path)
        pages = []
        for idx, page in enumerate(doc):
            pix = page.get_pixmap(dpi=300)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
            pages.append(bgr)
            print(f"  -> Page {idx+1}: shape={bgr.shape}")
    except Exception:
        traceback.print_exc()
        return

    for page_idx, bgr in enumerate(pages, 1):
        prefix = os.path.join(DEBUG_DIR, f"{stem}_p{page_idx}")
        print(f"\n--- Processing Page {page_idx} ---")

        # ---------------------------------------------------------
        # STAGE 1: Ingest & Filter
        # ---------------------------------------------------------
        print("[STAGE 1] Checking blank & ECG filter...")
        try:
            blank = is_blank_page(bgr)
            valid_ecg, reason = is_ecg_page(bgr)
            print(f"  -> is_blank={blank} | valid_ecg={valid_ecg} | reason='{reason}'")
            if blank or not valid_ecg:
                print("  !! STOPPED AT STAGE 1 (Save raw page to inspect why it failed)")
                cv2.imwrite(f"{prefix}_stage1_rejected.jpg", bgr)
                continue
        except Exception:
            print("  !! ERROR IN STAGE 1:")
            traceback.print_exc()
            continue

        # ---------------------------------------------------------
        # STAGE 2: Orientation & Preprocessing
        # ---------------------------------------------------------
        print("[STAGE 2] Auto-rotating upright...")
        try:
            upright_bgr, rot_angle = auto_rotate_upright(bgr)
            upright_path = f"{prefix}_stage2_upright.png"
            cv2.imwrite(upright_path, upright_bgr)
            print(f"  -> Rotated by {rot_angle}° | Saved: {upright_path}")
        except Exception:
            print("  !! ERROR IN STAGE 2:")
            traceback.print_exc()
            continue

        # ---------------------------------------------------------
        # STAGE 3: YOLOv8 Lead Detection & 4x3 Grid Assembly
        # ---------------------------------------------------------
        print("[STAGE 3] Detecting 12 leads & assembling 4x3 canvas...")
        try:
            canvas_4x3, cropped_leads, raw_boxes = crop_and_assemble_grid(upright_path)
            print(f"  -> Leads detected ({len(cropped_leads)}): {list(cropped_leads.keys())}")
            for lname, linfo in cropped_leads.items():
                print(f"     * {lname:<12}: conf={linfo.get('conf', 0):.3f} | bbox={linfo.get('bbox') or linfo.get('box')}")

            boxed_vis = draw_detected_leads_overlay(upright_bgr, cropped_leads)
            cv2.imwrite(f"{prefix}_stage3_boxes.jpg", boxed_vis)
            if canvas_4x3 is not None:
                cv2.imwrite(f"{prefix}_stage3_canvas4x3.png", canvas_4x3)
                print(f"  -> Saved visual boxes & 4x3 grid to {DEBUG_DIR}/")
            else:
                print("  !! WARNING: canvas_4x3 returned None!")
        except Exception:
            print("  !! ERROR IN STAGE 3:")
            traceback.print_exc()
            continue

        # ---------------------------------------------------------
        # STAGE 4B: OCR Telemetry Parser
        # ---------------------------------------------------------
        print("[STAGE 4B] Running OCR telemetry extraction...")
        try:
            ocr_data = parse_ecg_telemetry(upright_path, lead_boxes=raw_boxes)
            print(f"  -> OCR Output: {json.dumps(ocr_data, indent=2, default=str)}")
        except Exception:
            print("  !! ERROR IN STAGE 4B:")
            traceback.print_exc()
            ocr_data = {}

        # ---------------------------------------------------------
        # STAGE 4A: 1D Caliper Metrics & ConvNeXt Classifier
        # ---------------------------------------------------------
        print("[STAGE 4A] Running 1D waveform metrics & ConvNeXt inference...")
        try:
            wave_metrics = compute_waveform_metrics(
                cropped_leads,
                paper_speed_mms=ocr_data.get("paper_speed_mms"),
                chest_gain_scale=ocr_data.get("chest_gain_scale"),
            )
            print(f"  -> 1D Waveform Metrics: {json.dumps(wave_metrics, indent=2, default=str)}")

            caliper_img = render_caliper_evidence_plot(
                cropped_leads, paper_speed_mms=ocr_data.get("paper_speed_mms")
            )
            if caliper_img is not None:
                cv2.imwrite(f"{prefix}_stage4a_caliper.png", caliper_img)

            ai_pred = predict_ecg_class(canvas_4x3)
            thresholds = json.load(open(THRESHOLDS_PATH)) if os.path.exists(THRESHOLDS_PATH) else {}
            probs = ai_pred.get("all_probabilities", {})
            flagged = [c for c in DIAGNOSTIC_CLASSES if probs.get(c, 0) >= thresholds.get(c, 0.5)]
            print(f"  -> ConvNeXt Raw Probs : {probs}")
            print(f"  -> Calibrated Hits    : {flagged} (Thresholds: {thresholds})")
        except Exception:
            print("  !! ERROR IN STAGE 4A:")
            traceback.print_exc()
            continue

        # ---------------------------------------------------------
        # STAGE 5: Clinical Reconciliation
        # ---------------------------------------------------------
        print("[STAGE 5] Reconciling OCR + 1D Metrics + ConvNeXt...")
        try:
            final_report = reconcile_ecg_findings(ocr_data, wave_metrics, ai_pred)
            print(f"  -> Consensus : {final_report.get('ai_vs_machine_consensus')}")
            print(f"  -> Primary   : {final_report.get('primary_diagnosis')}")
            print(f"  -> Flags     : {final_report.get('clinical_flags')}")
        except Exception:
            print("  !! ERROR IN STAGE 5:")
            traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/debug_stages.py <path-to-ecg-pdf>")
        sys.exit(1)
    run_stage_by_stage(sys.argv[1])
