"""
Train a lightweight Stage 1 binary classifier (ECG vs NON_ECG) using MobileNetV3-Small.
Usage:
    .\\ecg_env\\Scripts\\python.exe train_stage1_classifier.py
"""
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ECG_DIR = Path("data/stage1_cls/ecg")
NON_ECG_DIR = Path("data/stage1_cls/non_ecg")
CTMT_DIR = Path("data/ctmt_pages")
MODEL_OUT = Path("models/stage1_ecg_classifier.pt")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class Random90Rotate:
    def __call__(self, img):
        k = random.choice([0, 1, 2, 3])
        return img.rotate(90 * k, expand=True) if k else img


class Stage1Dataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


def main():
    os.makedirs("models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ecg_imgs = [(p, 1.0) for p in sorted(ECG_DIR.glob("*.jpg"))]
    non_imgs = [(p, 0.0) for p in sorted(NON_ECG_DIR.glob("*.jpg"))]
    if CTMT_DIR.exists():
        non_imgs += [(p, 0.0) for p in sorted(CTMT_DIR.glob("*.jpg"))]
    all_samples = ecg_imgs + non_imgs
    labels = [s[1] for s in all_samples]

    train_s, val_s = train_test_split(all_samples, test_size=0.2, random_state=42, stratify=labels)
    print(f"Stage 1 Dataset: {len(ecg_imgs)} ECG | {len(non_imgs)} NON_ECG -> {len(train_s)} train | {len(val_s)} val")

    tf_train = transforms.Compose([
        Random90Rotate(),
        transforms.Resize((384, 384)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_loader = DataLoader(Stage1Dataset(train_s, tf_train), batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(Stage1Dataset(val_s, tf_val), batch_size=16, shuffle=False, num_workers=0)

    model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=1).to(device)
    pos_weight = torch.tensor([len(non_imgs) / max(1, len(ecg_imgs))], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    best_auroc = -1.0
    epochs = 12
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * imgs.size(0)
        tr_loss /= len(train_s)

        model.eval()
        probs, trues = [], []
        with torch.no_grad():
            for imgs, targets in val_loader:
                p = torch.sigmoid(model(imgs.to(device))).squeeze(1).cpu().numpy()
                probs.append(p)
                trues.append(targets.numpy())
        y_prob = np.concatenate(probs)
        y_true = np.concatenate(trues)
        auroc = roc_auc_score(y_true, y_prob)
        acc = float(np.mean((y_prob >= 0.5) == y_true))
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {tr_loss:.4f} | Val Acc: {acc:.4f} | Val AUROC: {auroc:.4f}")

        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  -> Saved best Stage 1 model to {MODEL_OUT} (AUROC: {best_auroc:.4f})")


if __name__ == "__main__":
    main()
