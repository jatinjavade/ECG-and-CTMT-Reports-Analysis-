import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from src.stage4a_signal_model import ECGConvNeXtClassifier, DIAGNOSTIC_CLASSES

CSV_PATH = "data/ptbxl_grids/labels.csv"
IMG_DIR = "data/ptbxl_grids/images"
MODEL_OUT = "models/ecg_classifier_convnext.pt"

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ECGConvNeXtClassifier (timm convnext_tiny) on: {device}")

    df = pd.read_csv(CSV_PATH)
    train_df = df[df["strat_fold"] <= 8]
    val_df = df[df["strat_fold"] >= 9]
    print(f"Dataset loaded: {len(train_df)} train | {len(val_df)} val")

    # Matches predict_ecg_class() in stage4a_signal_model.py: (512 H, 768 W) & [0, 1] scaling
    tf_train = transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.ToTensor(),
    ])

    # num_workers=0 prevents Windows spawn multiprocessing from duplicating RAM
    train_loader = DataLoader(ECGGridDataset(train_df, IMG_DIR, tf_train), batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(ECGGridDataset(val_df, IMG_DIR, tf_val), batch_size=8, shuffle=False, num_workers=0)

    model = ECGConvNeXtClassifier(num_classes=len(DIAGNOSTIC_CLASSES), pretrained=True).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    epochs = 6

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for step, (imgs, targets) in enumerate(train_loader, 1):
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * imgs.size(0)

            if step % 250 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | Batch Loss: {loss.item():.4f}")

        train_loss /= len(train_df)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, targets)
                val_loss += loss.item() * imgs.size(0)

        val_loss /= max(1, len(val_df))
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  -> Saved improved weights to {MODEL_OUT}")

    print("\nTraining complete! Launch Streamlit with: streamlit run app.py")


if __name__ == "__main__":
    main()
