import os
import shutil
import random

random.seed(42)
train_img_dir = "data/yolo_dataset/images/train"
train_lbl_dir = "data/yolo_dataset/labels/train"
val_img_dir = "data/yolo_dataset/images/val"
val_lbl_dir = "data/yolo_dataset/labels/val"

os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)

train_imgs = [f for f in sorted(os.listdir(train_img_dir)) if f.lower().endswith(".png")]
val_sample = random.sample(train_imgs, min(15, len(train_imgs)))

for fname in val_sample:
    base = os.path.splitext(fname)[0]
    shutil.move(os.path.join(train_img_dir, fname), os.path.join(val_img_dir, fname))
    txt_file = f"{base}.txt"
    if os.path.exists(os.path.join(train_lbl_dir, txt_file)):
        shutil.move(os.path.join(train_lbl_dir, txt_file), os.path.join(val_lbl_dir, txt_file))

print(f"Done! Train: {len(os.listdir(train_img_dir))} | Val: {len(os.listdir(val_img_dir))}")
