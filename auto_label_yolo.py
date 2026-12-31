import argparse
import os
import cv2
import numpy as np
from src.ocr_helper import extract_ocr_results

FORMAT_BOX_DIMS = {
    "4x3": (0.22, 0.14),
    "3x4": (0.28, 0.12),
    "2x6": (0.42, 0.10),
}

CLASS_MAP = {
    "I": 0, "II": 1, "III": 2,
    "AVR": 3, "AVL": 4, "AVF": 5,
    "V1": 6, "V2": 7, "V3": 8,
    "V4": 9, "V5": 10, "V6": 11
}

LABEL_ALIASES = {
    "I": "I", "1": "I", "|": "I",
    "II": "II", "11": "II", "||": "II",
    "III": "III", "111": "III", "|||": "III",
    "AVR": "AVR", "||AVR": "AVR", "AWR": "AVR",
    "AVL": "AVL", "||AVL": "AVL", "AWL": "AVL",
    "AVF": "AVF", "||AVF": "AVF", "AWF": "AVF",
    "V1": "V1", "||V1": "V1", "VI": "V1",
    "V2": "V2", "||V2": "V2",
    "V3": "V3", "||V3": "V3",
    "V4": "V4", "||V4": "V4",
    "V5": "V5", "||V5": "V5",
    "V6": "V6", "||V6": "V6"
}

def auto_generate_yolo_labels(img_dir, label_dir, fmt="4x3"):
    os.makedirs(label_dir, exist_ok=True)
    files = [f for f in sorted(os.listdir(img_dir)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    print(f"Scanning {len(files)} images in {img_dir} (format={fmt})...")
    labeled_count = 0
    w_ratio, h_ratio = FORMAT_BOX_DIMS.get(fmt, (0.22, 0.14))

    for fname in files:
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        items = extract_ocr_results(img)
        detected_anchors = {}

        for box, txt, conf in items:
            clean_txt = txt.upper().replace(" ", "").strip()
            if clean_txt in LABEL_ALIASES:
                lead = LABEL_ALIASES[clean_txt]
                pts = np.array(box)
                x_min, y_min = np.min(pts, axis=0)
                if lead not in detected_anchors:
                    detected_anchors[lead] = (x_min, y_min)

        if len(detected_anchors) < 4:
            print(f"  {fname}: Found only {len(detected_anchors)} anchors (needs manual labeling)")
            continue

        yolo_lines = []
        box_w = w * w_ratio
        box_h = h * h_ratio

        for lead, (ax, ay) in detected_anchors.items():
            cls_id = CLASS_MAP[lead]
            x1 = max(0, ax - 10)
            y1 = max(0, ay - box_h * 0.45)
            x2 = min(w, x1 + box_w)
            y2 = min(h, y1 + box_h)

            xc = ((x1 + x2) / 2.0) / w
            yc = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        txt_path = os.path.join(label_dir, os.path.splitext(fname)[0] + ".txt")
        with open(txt_path, "w") as f:
            f.write("\n".join(yolo_lines))
        labeled_count += 1
        print(f"  {fname}: Auto-labeled {len(yolo_lines)} leads")

    print(f"Done! Auto-generated YOLO labels for {labeled_count} images in {label_dir}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Input image folder (e.g. data/ecg_by_format/2x6)")
    parser.add_argument("--output", default=None, help="Output label folder (defaults to --input)")
    parser.add_argument("--format", choices=["4x3", "3x4", "2x6"], default="4x3", help="ECG grid format")
    args = parser.parse_args()

    if args.input:
        auto_generate_yolo_labels(args.input, args.output or args.input, fmt=args.format)
    else:
        auto_generate_yolo_labels("data/yolo_dataset/images/train", "data/yolo_dataset/labels/train", fmt=args.format)
        auto_generate_yolo_labels("data/yolo_dataset/images/val", "data/yolo_dataset/labels/val", fmt=args.format)
