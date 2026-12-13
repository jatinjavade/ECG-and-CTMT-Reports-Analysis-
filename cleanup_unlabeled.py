import os
import shutil

os.makedirs("data/unlabeled_pool/train", exist_ok=True)
os.makedirs("data/unlabeled_pool/val", exist_ok=True)

for split in ["train", "val"]:
    img_dir = f"data/yolo_dataset/images/{split}"
    lbl_dir = f"data/yolo_dataset/labels/{split}"
    moved = 0
    kept = 0

    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(".png"):
            continue
        base = os.path.splitext(fname)[0]
        txt_path = os.path.join(lbl_dir, f"{base}.txt")

        if not os.path.exists(txt_path) or os.path.getsize(txt_path) == 0:
            shutil.move(os.path.join(img_dir, fname), f"data/unlabeled_pool/{split}/{fname}")
            moved += 1
        else:
            kept += 1

    print(f"[{split.upper()}] Kept {kept} labeled images | Moved {moved} unlabeled images to unlabeled_pool")
