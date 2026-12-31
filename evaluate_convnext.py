import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, classification_report
from src.stage4a_signal_model import ECGConvNeXtClassifier, DIAGNOSTIC_CLASSES

CSV_PATH = "data/ptbxl_grids/labels.csv"
IMG_DIR = "data/ptbxl_grids/images"
WEIGHTS_PATH = "models/ecg_classifier_convnext.pt"

class EvalDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(os.path.join(self.img_dir, row["image"])) as im:
            img = self.transform(im.convert("RGB"))
        target = row[DIAGNOSTIC_CLASSES].values.astype(np.float32)
        return img, target

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(CSV_PATH)
    val_df = df[df["strat_fold"] >= 9].copy()
    print(f"Evaluating on validation split (strat_fold >= 9): {len(val_df)} images")

    tf = transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(EvalDataset(val_df, IMG_DIR, tf), batch_size=16, shuffle=False, num_workers=0)

    model = ECGConvNeXtClassifier(num_classes=len(DIAGNOSTIC_CLASSES), pretrained=False).to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device), strict=True)
    model.eval()

    all_probs, all_targets = [], []
    with torch.no_grad():
        for imgs, targets in loader:
            probs = torch.sigmoid(model(imgs.to(device))).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.numpy())

    y_prob = np.vstack(all_probs)
    y_true = np.vstack(all_targets)
    y_pred = (y_prob >= 0.5).astype(int)

    macro_auroc = roc_auc_score(y_true, y_prob, average="macro")
    micro_auroc = roc_auc_score(y_true, y_prob, average="micro")
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"\n=== Chapter 9 Validation Metrics (n={len(val_df)}) ===")
    print(f"Macro AUROC : {macro_auroc:.4f}")
    print(f"Micro AUROC : {micro_auroc:.4f}")
    print(f"Macro F1    : {macro_f1:.4f}")
    print(f"Precision   : {macro_prec:.4f}")
    print(f"Recall      : {macro_rec:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=DIAGNOSTIC_CLASSES, zero_division=0))

if __name__ == "__main__":
    main()
