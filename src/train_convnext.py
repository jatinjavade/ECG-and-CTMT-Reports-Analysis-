import argparse
import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from src.stage4a_signal_model import ECGConvNeXtClassifier, DIAGNOSTIC_CLASSES

CSV_PATH = "data/ptbxl_grids/labels.csv"
IMG_DIR = "data/ptbxl_grids/images"
MODEL_OUT = "models/ecg_classifier_convnext.pt"
CKPT_PATH = "models/convnext_checkpoint.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

os.makedirs("models", exist_ok=True)


class ECGGridDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(os.path.join(self.img_dir, row["image"])) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        target = torch.tensor(row[DIAGNOSTIC_CLASSES].values.astype("float32"))
        return img, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume training from models/convnext_checkpoint.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    print(f"Training ECGConvNeXtClassifier (timm convnext_tiny) on: {device} (bfloat16={use_bf16})")

    df = pd.read_csv(CSV_PATH)
    train_df = df[df["strat_fold"] <= 8]
    val_df = df[df["strat_fold"] >= 9]
    print(f"Dataset loaded: {len(train_df)} train | {len(val_df)} val")

    pos_counts = train_df[DIAGNOSTIC_CLASSES].sum(axis=0).values.astype(np.float32)
    neg_counts = len(train_df) - pos_counts
    pos_weight = np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 6.0)
    pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    print("Class pos_weight:", dict(zip(DIAGNOSTIC_CLASSES, np.round(pos_weight, 2))))

    tf_train = transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=255),
        transforms.ColorJitter(brightness=0.25, contrast=0.3),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.08), value=0.0),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # batch_size=4 + accum_steps=2 = effective batch size 8 using <1.5 GB VRAM
    batch_size = 4
    accum_steps = 2
    train_loader = DataLoader(ECGGridDataset(train_df, IMG_DIR, tf_train), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(ECGGridDataset(val_df, IMG_DIR, tf_val), batch_size=batch_size, shuffle=False, num_workers=0)

    model = ECGConvNeXtClassifier(num_classes=len(DIAGNOSTIC_CLASSES), pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    head_params = list(model.backbone.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    epochs = 15
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3e-5},
            {"params": head_params, "lr": 3e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_auroc = -1.0
    start_epoch = 1

    if args.resume and os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_auroc = ckpt["best_val_auroc"]
        print(f"Resumed from {CKPT_PATH} at epoch {start_epoch} (best Macro-AUROC: {best_val_auroc:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, targets) in enumerate(train_loader, 1):
            imgs, targets = imgs.to(device), targets.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(imgs)
                loss = criterion(logits, targets) / accum_steps

            loss.backward()
            train_loss += (loss.item() * accum_steps) * imgs.size(0)

            if step % accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 300 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | Batch Loss: {loss.item() * accum_steps:.4f}")

        scheduler.step()
        train_loss /= len(train_df)

        model.eval()
        val_loss = 0.0
        all_probs, all_targets = [], []
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(imgs)
                    loss = criterion(logits, targets)
                val_loss += loss.item() * imgs.size(0)
                all_probs.append(torch.sigmoid(logits).float().cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        val_loss /= max(1, len(val_df))
        y_prob = np.vstack(all_probs)
        y_true = np.vstack(all_targets)
        val_auroc = roc_auc_score(y_true, y_prob, average="macro")

        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Macro-AUROC: {val_auroc:.4f}"
        )

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  -> Saved improved weights to {MODEL_OUT} (Macro-AUROC: {best_val_auroc:.4f})")

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_auroc": best_val_auroc,
            },
            CKPT_PATH,
        )

    print(f"\nTraining complete! Best Val Macro-AUROC: {best_val_auroc:.4f}")


if __name__ == "__main__":
    main()
