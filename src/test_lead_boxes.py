import os
import sys
import glob
import tempfile
import cv2
import pymupdf
import numpy as np

from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.orient import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid

OUT_DIR = "outputs/lead_box_check"
RAW_PDF_DIR = "data/raw_pdfs"


def draw_detailed_boxes(upright_bgr, cropped_leads):
    vis = upright_bgr.copy()
    palette = {
        "I": (220, 70, 30), "II": (220, 70, 30), "III": (220, 70, 30),
        "aVR": (30, 130, 220), "aVL": (30, 130, 220), "aVF": (30, 130, 220),
        "V1": (30, 165, 65), "V2": (30, 165, 65), "V3": (30, 165, 65),
        "V4": (150, 50, 195), "V5": (150, 50, 195), "V6": (150, 50, 195),
        "Rhythm_Strip": (0, 110, 255),
    }
    for lead_name, info in cropped_leads.items():
        box = info.get("box") or info.get("bbox")
        if not box or len(box) < 4:
            continue
        x1, y1, x2, y2 = map(int, box[:4])
        color = palette.get(lead_name, (0, 165, 255))
        src_tag = info.get("source", "")[:4]
        label = f"{lead_name} [{src_tag} {info.get('conf', 0):.2f}]"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 4)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        y_top = max(0, y1 - th - 12)
        cv2.rectangle(vis, (x1, y_top), (x1 + tw + 10, y1), color, -1)
        cv2.putText(vis, label, (x1 + 5, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return vis


def test_stages_1_to_3(pdf_paths):
    os.makedirs(OUT_DIR, exist_ok=True)
    for pdf_path in pdf_paths:
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        doc = pymupdf.open(pdf_path)
        print(f"\n{'='*75}\nFILE: {os.path.basename(pdf_path)} ({len(doc)} page(s))")

        for page_idx, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=300)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)

            # STAGE 1
            if is_blank_page(bgr):
                print(f"  [Stage 1] Page {page_idx}: SKIPPED (Blank)")
                continue
            valid_ecg, reason = is_ecg_page(bgr)
            print(f"  [Stage 1] Page {page_idx}: valid={valid_ecg} ({reason})")
            if not valid_ecg:
                continue

            # STAGE 2
            upright_bgr, rot_angle = auto_rotate_upright(bgr)
            print(f"  [Stage 2] Page {page_idx}: Rotated by {rot_angle}°")

            # STAGE 3
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = os.path.join(tmp_dir, "upright.png")
                cv2.imwrite(tmp_path, upright_bgr)
                canvas_4x3, cropped_leads, _ = crop_and_assemble_grid(tmp_path)

            anchor_cnt = sum(1 for v in cropped_leads.values() if v.get("source") == "GridFree_Anchor")
            yolo_cnt = sum(1 for v in cropped_leads.values() if v.get("source") == "YOLOv8n")
            print(f"  [Stage 3] Page {page_idx}: Total={len(cropped_leads)} (Anchors={anchor_cnt}, YOLO={yolo_cnt}) -> {list(cropped_leads.keys())}")

            vis_img = draw_detailed_boxes(upright_bgr, cropped_leads)
            box_out = os.path.join(OUT_DIR, f"{stem}_p{page_idx}_boxes.jpg")
            grid_out = os.path.join(OUT_DIR, f"{stem}_p{page_idx}_grid4x3.png")

            cv2.imwrite(box_out, vis_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if canvas_4x3 is not None:
                cv2.imwrite(grid_out, canvas_4x3)


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(RAW_PDF_DIR, "*.pdf")))
    test_stages_1_to_3(targets)
