"""
Stage-by-stage diagnostic test for CardioScan AI (Stage 1 -> Stage 2 -> Stage 3).
Usage:
    .\ecg_env\Scripts\python.exe test_pipeline_stages.py
    .\ecg_env\Scripts\python.exe test_pipeline_stages.py --limit 10
"""
import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / "outputs"))

import cv2
import fitz
import numpy as np

from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.stage2_preprocess import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid
from src.stage4a_signal_model import draw_detected_leads_overlay


def test_pdf(pdf_path: Path) -> None:
    doc = fitz.open(str(pdf_path))
    print(f"\n=== {pdf_path.name} ({len(doc)} pages) ===")
    try:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=300)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

            h_p, w_p = bgr.shape[:2]
            if max(h_p, w_p) > 4000:
                sc = 4000.0 / max(h_p, w_p)
                bgr = cv2.resize(bgr, (int(w_p * sc), int(h_p * sc)), interpolation=cv2.INTER_AREA)

            if is_blank_page(bgr):
                print(f"  [Page {i + 1}] Stage 1: BLANK")
                continue

            ok, reason = is_ecg_page(bgr)
            print(f"  [Page {i + 1}] Stage 1: valid={ok} ({reason})")
            if not ok:
                continue

            upright, ang = auto_rotate_upright(bgr)
            print(f"  [Page {i + 1}] Stage 2: rot={ang}deg, size={upright.shape[1]}x{upright.shape[0]}")

            with tempfile.TemporaryDirectory() as td:
                up_path = os.path.join(td, "upright.png")
                cv2.imwrite(up_path, upright)
                canvas, leads, _ = crop_and_assemble_grid(up_path)

            sources = {}
            bboxes = {}
            for k, v in leads.items():
                src = v.get("source", "unknown")
                sources[src] = sources.get(src, 0) + 1
                bboxes[k] = v.get("bbox") or v.get("box")

            # Check for overlapping boxes (same lead detected under different names)
            overlaps = []
            names = list(bboxes.keys())
            for a_idx in range(len(names)):
                for b_idx in range(a_idx + 1, len(names)):
                    ba, bb = bboxes[names[a_idx]], bboxes[names[b_idx]]
                    if not ba or not bb:
                        continue
                    xA, yA = max(ba[0], bb[0]), max(ba[1], bb[1])
                    xB, yB = min(ba[2], bb[2]), min(ba[3], bb[3])
                    inter = max(0, xB - xA) * max(0, yB - yA)
                    if inter > 0:
                        areaA = max(1, (ba[2] - ba[0]) * (ba[3] - ba[1]))
                        areaB = max(1, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                        iou = inter / float(areaA + areaB - inter)
                        if iou > 0.5:
                            overlaps.append((names[a_idx], names[b_idx], round(iou, 2)))

            print(f"  [Page {i + 1}] Stage 3: leads={len(leads)}/13, sources={sources}")
            if overlaps:
                print(f"  [Page {i + 1}] WARNING Duplicate/Overlapping leads (IoU > 0.5): {overlaps}")

            out_dir = Path("outputs/stage_test")
            out_dir.mkdir(parents=True, exist_ok=True)
            vis_bgr = draw_detected_leads_overlay(upright, leads)
            vis_path = out_dir / f"{pdf_path.stem}_p{i + 1}_leads_boxed.jpg"
            cv2.imwrite(str(vis_path), vis_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  [Page {i + 1}] Saved visual proof: {vis_path}")
    finally:
        doc.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5, help="Number of PDFs to test")
    parser.add_argument("--path", type=str, default="data/raw_pdfs", help="Path to a PDF file or folder of PDFs")
    args = parser.parse_args()

    target = Path(args.path)
    if target.is_file():
        pdfs = [target]
    elif target.is_dir():
        pdfs = sorted(target.glob("*.pdf"))[: args.limit]
    else:
        print(f"Path not found: {target}")
        return

    if not pdfs:
        print(f"No PDFs found at: {target}")
        return

    for pdf_path in pdfs:
        test_pdf(pdf_path)


if __name__ == "__main__":
    main()
