import os
import json
import glob
import tempfile
import cv2
import pymupdf
import numpy as np

from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.orient import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid
from src.stage4a_signal_model import DIAGNOSTIC_CLASSES, compute_waveform_metrics, predict_ecg_class
from src.stage4b_ocr_parser import parse_ecg_telemetry
from src.stage5_reconcile import reconcile_ecg_findings

RAW_PDF_DIR = "data/raw_pdfs"
THRESHOLDS_PATH = "models/optimal_thresholds.json"

def load_thresholds():
    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH, "r") as f:
            return json.load(f)
    return {c: 0.50 for c in DIAGNOSTIC_CLASSES}

def render_pdf_pages(pdf_path, dpi=300):
    doc = pymupdf.open(pdf_path)
    pages = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        else:
            bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        pages.append(bgr)
    return pages

def run_real_pipeline_test(max_files=8):
    thresholds = load_thresholds()
    pdf_files = sorted(glob.glob(os.path.join(RAW_PDF_DIR, "*.pdf")))[:max_files]

    if not pdf_files:
        print(f"No PDFs found in {RAW_PDF_DIR}")
        return

    print(f"Testing {len(pdf_files)} real PDFs through Stages 1-5...\n")

    for pdf_path in pdf_files:
        fname = os.path.basename(pdf_path)
        print("=" * 85)
        print(f"FILE: {fname}")
        pages = render_pdf_pages(pdf_path, dpi=300)

        ecg_found = False
        for page_idx, bgr in enumerate(pages, 1):
            if bgr is None or is_blank_page(bgr):
                continue
            valid_ecg, reason = is_ecg_page(bgr)
            if not valid_ecg:
                print(f"  [Page {page_idx} skipped: {reason}]")
                continue

            ecg_found = True
            upright_bgr, rot_angle = auto_rotate_upright(bgr)

            with tempfile.TemporaryDirectory() as tmp_dir:
                upright_path = os.path.join(tmp_dir, "upright.png")
                cv2.imwrite(upright_path, upright_bgr)

                canvas_4x3, cropped_leads, raw_boxes = crop_and_assemble_grid(upright_path)
                ocr_data = parse_ecg_telemetry(upright_path, lead_boxes=raw_boxes)
                wave_metrics = compute_waveform_metrics(
                    cropped_leads,
                    paper_speed_mms=ocr_data.get("paper_speed_mms"),
                    chest_gain_scale=ocr_data.get("chest_gain_scale"),
                )
                ai_pred = predict_ecg_class(canvas_4x3)
                final_report = reconcile_ecg_findings(ocr_data, wave_metrics, ai_pred)

            probs = ai_pred.get("all_probabilities", {})
            calibrated_hits = [
                c for c in DIAGNOSTIC_CLASSES
                if probs.get(c, 0.0) >= thresholds.get(c, 0.50)
            ]

            print(f"  [Page {page_idx} | Rotated: {rot_angle}° | Leads Detected: {len(cropped_leads)}]")
            print(f"  Printed OCR Diagnosis : {ocr_data.get('printed_diagnosis') or ocr_data.get('machine_diagnosis') or ocr_data.get('raw_diagnostic_lines') or 'None parsed'}")
            print(f"  OCR Intervals         : HR={ocr_data.get('heart_rate_bpm')} | PR={ocr_data.get('pr_ms')} | QRS={ocr_data.get('qrs_ms')} | QTc={ocr_data.get('qtc_ms')}")
            print(f"  ConvNeXt Probs        : " + " | ".join(f"{c}: {probs.get(c, 0):.3f}" for c in DIAGNOSTIC_CLASSES))
            print(f"  Calibrated Prediction : {', '.join(calibrated_hits) if calibrated_hits else 'None above threshold'} (Top: {ai_pred.get('primary_class')})")
            print(f"  Stage 5 Consensus     : {final_report.get('ai_vs_machine_consensus')} | Primary: {final_report.get('primary_diagnosis')}")

        if not ecg_found:
            print("  No ECG pages passed Stage 1 filter.")

if __name__ == "__main__":
    run_real_pipeline_test(max_files=8)
