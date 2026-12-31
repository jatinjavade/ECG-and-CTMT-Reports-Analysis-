import os
import json
import glob
import torch
from PIL import Image
from torchvision import transforms
import src.train_convnext as tc

CLASSES = getattr(tc, "DIAGNOSTIC_CLASSES", ["NORM", "MI", "STTC", "CD", "HYP", "ARR"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = getattr(tc, "MODEL_OUT", "models/ecg_classifier_convnext.pt")
THRESHOLDS_PATH = "models/optimal_thresholds.json"

# Point this to your folder of real ECG/CTMT PDFs or images
REAL_DATA_DIR = "data/real_ecgs"

def load_thresholds():
    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH, "r") as f:
            return json.load(f)
    return {c: 0.50 for c in CLASSES}

def get_transform():
    mean = getattr(tc, "IMAGENET_MEAN", [0.485, 0.456, 0.406])
    std = getattr(tc, "IMAGENET_STD", [0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize((512, 768)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

def pdf_to_images(pdf_path):
    """Converts a PDF into a list of PIL RGB Images using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages.append(img)
    return pages

def run_real_inference(input_dir=REAL_DATA_DIR):
    thresholds = load_thresholds()
    tf = get_transform()

    model = tc.ECGConvNeXtClassifier(num_classes=len(CLASSES), pretrained=False).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    files = sorted(
        glob.glob(os.path.join(input_dir, "*.pdf")) +
        glob.glob(os.path.join(input_dir, "*.png")) +
        glob.glob(os.path.join(input_dir, "*.jpg")) +
        glob.glob(os.path.join(input_dir, "*.jpeg"))
    )

    if not files:
        print(f"No PDF or image files found in '{input_dir}'. Update REAL_DATA_DIR to your real ECG folder.")
        return

    print(f"Running inference on {len(files)} real file(s) using thresholds: {thresholds}\n")

    for file_path in files:
        fname = os.path.basename(file_path)
        if file_path.lower().endswith(".pdf"):
            images = pdf_to_images(file_path)
        else:
            images = [Image.open(file_path).convert("RGB")]

        for page_idx, img in enumerate(images, 1):
            # Optional: crop out top 20% header if your real scans have patient text at top
            # w, h = img.size
            # img = img.crop((0, int(h * 0.20), w, h))

            tensor = tf(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
                    probs = torch.sigmoid(model(tensor)).float().cpu().numpy()[0]

            prob_str = " | ".join(f"{c}: {probs[i]:.2f}" for i, c in enumerate(CLASSES))
            flagged = [c for i, c in enumerate(CLASSES) if probs[i] >= thresholds[c]]
            pred_label = ", ".join(flagged) if flagged else "Uncertain / Below Threshold"

            print(f"[{fname} - Page {page_idx}]")
            print(f"  Probabilities : {prob_str}")
            print(f"  Prediction    : {pred_label}\n")

if __name__ == "__main__":
    run_real_inference()
