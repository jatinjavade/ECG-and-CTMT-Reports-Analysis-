import json
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

import src.train_convnext as tc

CLASSES = getattr(tc, "DIAGNOSTIC_CLASSES", ["NORM", "MI", "STTC", "CD", "HYP", "ARR"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CSV_PATH = getattr(tc, "CSV_PATH", "data/ptbxl_grids/labels.csv")
IMG_DIR = getattr(tc, "IMG_DIR", "data/ptbxl_grids")
MODEL_PATH = getattr(tc, "MODEL_OUT", "models/ecg_classifier_convnext.pt")
THRESHOLDS_OUT = "models/optimal_thresholds.json"


def get_val_transform():
    mean = getattr(tc, "IMAGENET_MEAN", [0.485, 0.456, 0.406])
    std = getattr(tc, "IMAGENET_STD", [0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def evaluate_and_tune():
    # 1. Load exact validation split (strat_fold >= 9)
    df = pd.read_csv(CSV_PATH)
    val_df = df[df["strat_fold"] >= 9].reset_index(drop=True)
    print(f"Loaded validation set: {len(val_df)} samples")

    val_dataset = tc.ECGGridDataset(val_df, IMG_DIR, get_val_transform())
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

    # 2. Load best saved ConvNeXt weights
    model = tc.ECGConvNeXtClassifier(num_classes=len(CLASSES), pretrained=False).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    all_probs = []
    all_targets = []

    # 3. Run inference in bfloat16
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
                logits = model(images)
                probs = torch.sigmoid(logits)
            all_probs.append(probs.float().cpu().numpy())
            all_targets.append(labels.numpy())

    y_prob = np.vstack(all_probs)
    y_true = np.vstack(all_targets)

    # 4. Compute per-class metrics and find optimal F1 threshold
    optimal_thresholds = {}
    aurocs = []

    print(f"\n{'Class':<8} | {'Positives':<9} | {'AUROC':<8} | {'Best Thresh':<11} | {'F1':<8} | {'Precision':<9} | {'Recall':<8}")
    print("-" * 78)

    for idx, cls_name in enumerate(CLASSES):
        true_c = y_true[:, idx]
        prob_c = y_prob[:, idx]
        pos_count = int(true_c.sum())

        auroc = roc_auc_score(true_c, prob_c)
        aurocs.append(auroc)

        best_thresh = 0.50
        best_f1 = 0.0
        for thresh in np.arange(0.10, 0.91, 0.01):
            preds = (prob_c >= thresh).astype(int)
            score = f1_score(true_c, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thresh = float(round(thresh, 2))

        final_preds = (prob_c >= best_thresh).astype(int)
        prec = precision_score(true_c, final_preds, zero_division=0)
        rec = recall_score(true_c, final_preds, zero_division=0)

        optimal_thresholds[cls_name] = best_thresh
        print(f"{cls_name:<8} | {pos_count:<9} | {auroc:<8.4f} | {best_thresh:<11.2f} | {best_f1:<8.4f} | {prec:<9.4f} | {rec:<8.4f}")

    print("-" * 78)
    print(f"Macro-AUROC: {np.mean(aurocs):.4f}")

    # 5. Save thresholds for inference
    with open(THRESHOLDS_OUT, "w") as f:
        json.dump(optimal_thresholds, f, indent=2)
    print(f"Saved optimal thresholds to {THRESHOLDS_OUT}")


if __name__ == "__main__":
    evaluate_and_tune()
