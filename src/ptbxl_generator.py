import ast
import os
import cv2
import numpy as np
import pandas as pd
import wfdb

PTBXL_DIR = "data/ptbxl"
OUT_IMG_DIR = "data/ptbxl_grids/images"
OUT_CSV = "data/ptbxl_grids/labels.csv"
os.makedirs(OUT_IMG_DIR, exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP", "ARR"]
LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PTBXL_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

scp_df = pd.read_csv(os.path.join(PTBXL_DIR, "scp_statements.csv"), index_col=0)
diag_map = scp_df[scp_df["diagnostic"] == 1]["diagnostic_class"].to_dict()
rhythm_codes = set(scp_df[scp_df["rhythm"] == 1].index)

df = pd.read_csv(os.path.join(PTBXL_DIR, "ptbxl_database.csv"))

def render_4x3_grid(signal_100hz, img_w=768, img_h=512):
    """Renders 12-lead 100Hz signal into a clean 4x3 grid image matching stage3_lead_cropper."""
    canvas = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255
    cell_w = img_w // 4
    cell_h = img_h // 3

    for x in range(0, img_w, 16):
        cv2.line(canvas, (x, 0), (x, img_h), (235, 235, 242), 1)
    for y in range(0, img_h, 16):
        cv2.line(canvas, (0, y), (img_w, y), (235, 235, 242), 1)

    for idx, lead_name in enumerate(LEAD_ORDER):
        col = idx // 3
        row = idx % 3
        ptb_idx = PTBXL_LEADS.index(lead_name.upper())

        start_sample = col * 250
        seg = signal_100hz[start_sample : start_sample + 250, ptb_idx]
        seg = np.nan_to_num(seg, nan=0.0)

        x0 = col * cell_w
        y0 = row * cell_h
        mid_y = y0 + cell_h // 2

        xs = np.linspace(x0 + 8, x0 + cell_w - 8, len(seg)).astype(np.int32)
        ys = np.clip(mid_y - (seg * 35.0), y0 + 6, y0 + cell_h - 6).astype(np.int32)

        pts = np.column_stack((xs, ys)).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=False, color=(20, 20, 20), thickness=1, lineType=cv2.LINE_AA)

        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + cell_h), (180, 180, 180), 1)
        cv2.putText(canvas, lead_name, (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    return canvas

rows = []
print("Rendering synthetic 4x3 ECG grid images from downloaded PTB-XL records...")

for _, row in df.iterrows():
    rec_rel = row["filename_lr"]
    rec_full = os.path.join(PTBXL_DIR, rec_rel)
    if not os.path.exists(rec_full + ".dat"):
        continue

    scp_dict = ast.literal_eval(row["scp_codes"])
    labels = {c: 0 for c in CLASSES}
    for code, likelihood in scp_dict.items():
        if likelihood >= 50.0:
            if code in diag_map and diag_map[code] in labels:
                labels[diag_map[code]] = 1
            if code in rhythm_codes and code != "SR":
                labels["ARR"] = 1

    if sum(labels.values()) == 0:
        labels["NORM"] = 1

    record = wfdb.rdrecord(rec_full)
    grid_img = render_4x3_grid(record.p_signal)

    ecg_id = int(row["ecg_id"])
    img_name = f"{ecg_id}.png"
    cv2.imwrite(os.path.join(OUT_IMG_DIR, img_name), grid_img)

    entry = {"image": img_name, "strat_fold": int(row["strat_fold"])}
    entry.update(labels)
    rows.append(entry)

    if len(rows) % 500 == 0:
        print(f"  Rendered {len(rows)} 4x3 grid images...")

out_df = pd.DataFrame(rows)
out_df.to_csv(OUT_CSV, index=False)
print(f"Done! Saved {len(out_df)} images and {OUT_CSV}. Next: run 'python src/train_convnext.py'")
