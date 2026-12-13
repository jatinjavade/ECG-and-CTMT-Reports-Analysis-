import os
import sys
import cv2
import pymupdf
import numpy as np
from src.stage2_preprocess import auto_rotate_upright, normalize_shadows_and_grid
from src.stage3_lead_cropper import crop_and_assemble_grid

# Default to data/raw_pdf/12.pdf, or pass any filename: python check_12_leads.py 5.pdf
pdf_name = sys.argv[1] if len(sys.argv) > 1 else "12.pdf"
pdf_path = pdf_name if os.path.exists(pdf_name) else os.path.join("data", "raw_pdfs", pdf_name)

print(f"Testing on: {pdf_path}")
doc = pymupdf.open(pdf_path)
pix = doc[0].get_pixmap(dpi=200)
img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)

up, ang = auto_rotate_upright(img)
clean = normalize_shadows_and_grid(up)
cv2.imwrite("temp_clean.png", clean)

grid, leads, _ = crop_and_assemble_grid("temp_clean.png")
cv2.imwrite("debug_4x3_grid.png", grid)

print(f"Rotation: {ang}° | Total Leads Detected: {len(leads)}")
for k, v in sorted(leads.items()):
    print(f"  {k:<12} -> {v.get('source', 'YOLO'):<17} | conf={v['conf']} | box={v['box']}")

expected = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
missing = [l for l in expected if l not in leads]
print(f"Missing: {missing}")
