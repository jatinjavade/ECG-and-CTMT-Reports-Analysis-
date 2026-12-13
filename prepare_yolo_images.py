import os
import fitz
import cv2
import numpy as np
from src.stage1_ingest_filter import is_blank_page
from src.stage2_preprocess import auto_rotate_upright

os.makedirs("data/raw_pdfs", exist_ok=True)
os.makedirs("data/raw_images", exist_ok=True)
os.makedirs("data/yolo_dataset/images/train", exist_ok=True)
os.makedirs("data/yolo_dataset/images/val", exist_ok=True)

count = 0

def process_and_save_ecg(bgr, base_name):
    global count
    if bgr is None or is_blank_page(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)):
        return

    # Only auto-rotate upright; keep crisp 300 DPI natural colors (no blurry grid filter)
    upright, angle = auto_rotate_upright(bgr)

    split = "val" if count % 5 == 0 else "train"
    out_name = f"{base_name}.png"
    cv2.imwrite(f"data/yolo_dataset/images/{split}/{out_name}", upright)
    count += 1
    print(f"  {base_name}: Saved [{split}] -> {out_name} (Rotated {angle}°)")

img_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
for fname in sorted(os.listdir("data/raw_images")):
    if fname.lower().endswith(img_exts):
        bgr = cv2.imread(os.path.join("data/raw_images", fname))
        process_and_save_ecg(bgr, os.path.splitext(fname)[0])

for pdf_name in sorted(os.listdir("data/raw_pdfs")):
    if pdf_name.lower().endswith(".pdf"):
        doc = fitz.open(os.path.join("data/raw_pdfs", pdf_name))
        for p_idx in range(len(doc)):
            pix = doc[p_idx].get_pixmap(dpi=300)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            process_and_save_ecg(bgr, f"{os.path.splitext(pdf_name)[0]}_p{p_idx+1}")

print(f"\nDone! Total sharp, full-color ECG images saved: {count}")
