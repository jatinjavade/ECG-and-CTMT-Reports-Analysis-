"""
Extract upright ECG pages from any PDF folder using Stage 1 + Stage 2.
Usage:
    .\\ecg_env\\Scripts\\python.exe extract_ecg_pages.py --input "C:\\path\\to\\pdfs" --output "data\\ecg_by_format\\Raw"
"""
import argparse
from pathlib import Path

import cv2
import fitz
import numpy as np

from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.stage2_preprocess import auto_rotate_upright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", default=None, help="One or more PDF files or folders (omit to paste interactively)")
    parser.add_argument("--output", default="data/ecg_by_format/Raw", help="Output folder for upright ECG images")
    parser.add_argument("--ctmt-output", default="data/ctmt_pages", help="Output folder for detected CTMT pages")
    parser.add_argument("--limit", type=int, default=0, help="Max number of PDFs to process (0 = all)")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctmt_dir = Path(args.ctmt_output)
    ctmt_dir.mkdir(parents=True, exist_ok=True)

    raw_inputs = args.input
    if not raw_inputs:
        print("Paste PDF paths (one per line), then press Enter on an empty line:")
        raw_inputs = []
        while True:
            line = input().strip().strip('"').strip("'")
            if not line:
                break
            raw_inputs.append(line)

    pdfs = []
    for item in raw_inputs:
        p = Path(item)
        if p.is_file():
            pdfs.append(p)
        elif p.is_dir():
            pdfs.extend(sorted(p.glob("*.pdf")))
    if args.limit > 0:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print("No PDFs found.")
        return

    saved = 0
    for pdf_path in pdfs:
        doc = fitz.open(str(pdf_path))
        print(f"\n=== {pdf_path.name} ({len(doc)} pages) ===")
        try:
            for i, page in enumerate(doc):
                out_path = out_dir / f"{pdf_path.stem}_p{i + 1}.jpg"
                if out_path.exists():
                    print(f"  [Page {i + 1}] SKIPPED (already exists: {out_path.name})")
                    continue
                pix = page.get_pixmap(dpi=300)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                elif pix.n == 3:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                else:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

                h, w = bgr.shape[:2]
                if max(h, w) > 4000:
                    s = 4000.0 / max(h, w)
                    bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

                if is_blank_page(bgr):
                    print(f"  [Page {i + 1}] NON_ECG (BLANK)")
                    continue
                ok, reason = is_ecg_page(bgr)
                if not ok:
                    if reason.startswith("EXCLUDED_CTMT"):
                        ctmt_path = ctmt_dir / f"{pdf_path.stem}_p{i + 1}.jpg"
                        if not ctmt_path.exists():
                            cv2.imwrite(str(ctmt_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        print(f"  [Page {i + 1}] CTMT -> {ctmt_path.name} ({reason})")
                    else:
                        print(f"  [Page {i + 1}] NON_ECG ({reason})")
                    continue

                upright, ang = auto_rotate_upright(bgr)
                cv2.imwrite(str(out_path), upright, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1
                print(f"  [Page {i + 1}] ECG -> {out_path.name} ({reason}, rot={ang}deg)")
        finally:
            doc.close()

    print(f"\nDone! Saved {saved} upright ECG images to {out_dir}")


if __name__ == "__main__":
    main()
