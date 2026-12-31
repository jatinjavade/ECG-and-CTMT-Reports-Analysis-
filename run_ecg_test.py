import argparse
import os
import sys
from pathlib import Path
import cv2
import fitz
import numpy as np

os.environ["YOLO_CONFIG_DIR"] = os.path.join(os.getcwd(), "outputs", ".ultralytics")
sys.path.insert(0, os.getcwd())

from src.orient import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid

ALL_12_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def process_pdf(pdf_path: Path, out_dir: Path):
    doc = fitz.open(str(pdf_path))
    for page_idx in range(len(doc)):
        pix = doc[page_idx].get_pixmap(dpi=200)
        bgr = cv2.cvtColor(
            np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n),
            cv2.COLOR_RGB2BGR,
        )
        upright_bgr, rot_angle = auto_rotate_upright(bgr)
        if rot_angle is None:
            print(f"{pdf_path.name} [page {page_idx + 1}]: skipped (needs manual rotation)")
            continue

        tmp_path = out_dir / f"{pdf_path.stem}_p{page_idx + 1}_upright.png"
        cv2.imwrite(str(tmp_path), upright_bgr)

        _, cropped_leads, _ = crop_and_assemble_grid(str(tmp_path))
        if not cropped_leads:
            print(f"{pdf_path.name} [page {page_idx + 1}]: rot={rot_angle}° | FAILED (unclear layout)")
            continue

        vis = upright_bgr.copy()
        found_12 = [k for k in ALL_12_LEADS if k in cropped_leads]
        missed_12 = [k for k in ALL_12_LEADS if k not in cropped_leads]
        for ld, info in cropped_leads.items():
            x1, y1, x2, y2 = info["box"]
            tag = "estimated" if info.get("source") == "estimated" else "detected"
            color = (0, 165, 255) if tag == "estimated" else (0, 200, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{ld} [{tag}]", (x1 + 4, max(20, y1 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        out_vis = out_dir / f"{pdf_path.stem}_p{page_idx + 1}_boxes.png"
        cv2.imwrite(str(out_vis), vis)
        print(
            f"{pdf_path.name} [page {page_idx + 1}]: rot={rot_angle}° | "
            f"{len(found_12)}/12 leads | missed={missed_12 or 'None'} | saved={out_vis}"
        )
    doc.close()


def main():
    parser = argparse.ArgumentParser(description="Run ECG rotation + lead detection on a PDF or folder.")
    parser.add_argument("path", help="Path to a PDF file or a directory of PDFs")
    parser.add_argument("--out", default="outputs/task2_test_v2", help="Output directory")
    args = parser.parse_args()

    target = Path(args.path)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
    for pdf in pdfs:
        process_pdf(pdf, out_dir)


if __name__ == "__main__":
    main()
