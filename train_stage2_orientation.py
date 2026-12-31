"""
Train a 4-class Stage 2 ECG Orientation Classifier (0, 90, 180, 270 deg) using MobileNetV3-Small.
Preserves aspect ratio via white letterbox padding (pad_to_square).
Usage:
    .\\ecg_env\\Scripts\\python.exe train_stage2_orientation.py
"""
import os
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

Image.MAX_IMAGE_PIXELS = None

ANGLES = [0, 90, 180, 270]
MODEL_OUT = Path("models/stage2_orientation_classifier.pt")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pad_to_square(img: Image.Image, target_size: int = 384) -> Image.Image:
    w, h = img.size
    scale = target_size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    pad_w = target_size - nw
    pad_h = target_size - nh
    padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
    return ImageOps.expand(resized, padding, fill=(255, 255, 255))


class OrientationDataset(Dataset):
    def __init__(self, img_paths, transform=None):
        self.samples = [(p, cls_idx) for p in img_paths for cls_idx in range(4)]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, cls_idx = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        # Rotate clockwise by ANGLES[cls_idx]; PIL rotate() is counter-clockwise
        if ANGLES[cls_idx] != 0:
            img = img.rotate(-ANGLES[cls_idx], expand=True)
        img = pad_to_square(img, 384)
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(cls_idx, dtype=torch.long)


def main():
    os.makedirs("models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seen = set()
    img_paths = []
    exts = {".jpg", ".jpeg", ".png"}
    search_dirs = [
        Path("data/ecg_by_format/2x6"),
        Path("data/ecg_by_format/3x4"),
        Path("data/ecg_by_format/4x3"),
        Path("data/ecg_by_format/Raw"),
        Path("data/yolo_dataset/images/train"),
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    img_paths.append(p)

    if len(img_paths) < 10:
        print(f"Not enough upright images found ({len(img_paths)}).")
        return

    train_p, val_p = train_test_split(img_paths, test_size=0.2, random_state=42)
    print(f"Orientation Dataset: {len(train_p)} train imgs ({len(train_p)*4} samples) | {len(val_p)} val imgs ({len(val_p)*4} samples)")

    tf_train = transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tf_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_loader = DataLoader(OrientationDataset(train_p, tf_train), batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(OrientationDataset(val_p, tf_val), batch_size=16, shuffle=False, num_workers=0)

    model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=4, drop_rate=0.2).to(device)
    criterion = nn.CrossEntropyLoss()
    epochs = 20
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_acc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * imgs.size(0)
        tr_loss /= len(train_loader.dataset)
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                preds = model(imgs.to(device)).argmax(dim=1).cpu()
                correct += int((preds == targets).sum().item())
                total += targets.size(0)
        val_acc = correct / max(1, total)
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {tr_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  -> Saved best Stage 2 orientation model to {MODEL_OUT} (Val Acc: {best_acc:.4f})")


if __name__ == "__main__":
    main()
