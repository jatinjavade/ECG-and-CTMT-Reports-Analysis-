"""Batch OCR runner for all PDFs in data/raw_pdfs.

Runs rendering, page filter, rotation, lead detection, and OCR on every page,
writing anonymized results to outputs/ocr_results.csv with resume support.
"""
import csv
import glob
import os
import sys
import time

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.getcwd(), "outputs"))
sys.path.insert(0, os.getcwd())

import cv2
import fitz
import numpy as np

from src.stage1_ingest_filter import is_ecg_page
from src.stage2_preprocess import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid
from src.stage4b_ocr_parser import parse_ecg_telemetry

FIELDS = [
    "heart_rate_bpm",
    "pr_ms",
    "qrs_ms",
    "qt_ms",
    "qtc_ms",
    "axis_P",
    "axis_QRS",
    "axis_T",
]

CSV_COLUMNS = (
    ["report_number", "page", "rotation", "applied_rotation_deg"]
    + [col for f in FIELDS for col in (f, f"{f}_status")]
    + ["seconds_taken", "error"]
)


def _load_completed(csv_path: str) -> set[tuple[int, int]]:
    completed = set()
    if not os.path.exists(csv_path):
        return completed
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                completed.add((int(row["report_number"]), int(row["page"])))
            except (KeyError, ValueError):
                continue
    return completed


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    pdfs = sorted(glob.glob(os.path.join("data", "raw_pdfs", "*.pdf")))

    index_path = os.path.join("outputs", "report_index.csv")
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["report_number", "filename"])
        for idx, pdf_path in enumerate(pdfs, 1):
            writer.writerow([idx, os.path.basename(pdf_path)])

    csv_path = os.path.join("outputs", "ocr_results_v3.csv")
    completed = _load_completed(csv_path)
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            f.flush()

        for report_num, pdf_path in enumerate(pdfs, 1):
            try:
                doc = fitz.open(pdf_path)
            except Exception as exc:
                row = {c: "" for c in CSV_COLUMNS}
                row.update({
                    "report_number": report_num,
                    "page": 0,
                    "seconds_taken": 0.0,
                    "error": f"PDF open error: {exc}",
                })
                writer.writerow(row)
                f.flush()
                continue

            for page_idx in range(len(doc)):
                page_num = page_idx + 1
                if (report_num, page_num) in completed:
                    continue

                t0 = time.perf_counter()
                row = {c: "" for c in CSV_COLUMNS}
                row["report_number"] = report_num
                row["page"] = page_num

                try:
                    pix = doc[page_idx].get_pixmap(dpi=300)
                    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                        pix.height, pix.width, pix.n
                    )
                    bgr = cv2.cvtColor(
                        img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR
                    )

                    valid_ecg, reason = is_ecg_page(bgr)
                    if not valid_ecg:
                        row["error"] = f"Skipped non-ECG: {reason}"
                        row["seconds_taken"] = round(time.perf_counter() - t0, 2)
                        writer.writerow(row)
                        f.flush()
                        continue

                    upright_bgr, rot_angle = auto_rotate_upright(bgr)
                    row["rotation"] = rot_angle if rot_angle is not None else "None"
                    if rot_angle is None:
                        row["error"] = "Skipped: needs manual rotation"
                        row["seconds_taken"] = round(time.perf_counter() - t0, 2)
                        writer.writerow(row)
                        f.flush()
                        continue

                    upright_path = os.path.join(
                        "outputs", f"report_{report_num}_p{page_num}_upright.png"
                    )
                    cv2.imwrite(upright_path, upright_bgr)

                    canvas_4x3, _, raw_boxes = crop_and_assemble_grid(upright_path)
                    if canvas_4x3 is None:
                        row["error"] = "Lead detection failed (OCR ran without lead boxes)"
                        ocr_data = parse_ecg_telemetry(upright_path)
                    else:
                        ocr_data = parse_ecg_telemetry(upright_path, lead_boxes=raw_boxes)
                    row["applied_rotation_deg"] = ocr_data.get("applied_rotation_deg", 0)
                    fs = ocr_data.get("field_status", {})
                    axes = ocr_data.get("axes_deg", {})

                    for field in ("heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms"):
                        row[field] = ocr_data.get(field)
                        row[f"{field}_status"] = fs.get(field, "")
                    for axis in ("P", "QRS", "T"):
                        field = f"axis_{axis}"
                        row[field] = axes.get(axis)
                        row[f"{field}_status"] = fs.get(field, "")

                except Exception as exc:
                    row["error"] = str(exc)

                row["seconds_taken"] = round(time.perf_counter() - t0, 2)
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
