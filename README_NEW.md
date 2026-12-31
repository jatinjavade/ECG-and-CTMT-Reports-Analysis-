# Automated 12-Lead ECG Interpretation & Telemetry Verification

*This README reflects the current state of the repository, verified directly against the codebase. Items not directly verified by execution are marked **Not verified**.*

---

## 1. Project Purpose & Current Status

- **Purpose**: End-to-end automated 12-lead ECG interpretation and telemetry verification from hospital patient PDFs and images (`app.py`, `backend/main.py`). It filters out blank/non-ECG/CTMT pages, rotates pages upright, detects the 12 leads + rhythm strips, extracts 1D waveforms to compute intervals/ST deviations, classifies the 4x3 ECG grid into 6 diagnostic classes, reads printed machine telemetry via OCR, and reconciles both streams.
- **Current Status**: Active prototype with a working 5-stage Python pipeline (`src/`), Streamlit UI (`app.py`), FastAPI + SQLite backend (`backend/main.py`, `backend/db.py`), and Next.js frontend (`frontend/`).

---

## 2. Features & Verification Status

| Feature | Status | Evidence |
| :--- | :--- | :--- |
| **Stage 1: Blank & Non-ECG / CTMT Page Filtering** (`src/stage1_ingest_filter.py`) | **Working** | Executed across 63 PDFs in `data/raw_pdfs`: 61 ECG pages passed, 2 non-ECG pages skipped (`outputs/lead_detect_v3/summary.json`). |
| **Stage 2: Auto-Rotation & Deskew** (`src/orient.py`) | **Working** | Executed on 61 ECG pages: 60 rotated upright, 1 skipped (`outputs/lead_detect_v3/summary.json`). |
| **Stage 3: Hybrid Lead Detection & Rhythm Strips** (`src/lead_detect.py`) | **Working** | Executed on 60 rotated pages: 713 12-lead boxes (`699` detected, `9` corrected, `5` estimated) and 52 rhythm strips (`outputs/lead_detect_v3/summary.json`). |
| **Stage 3: 4x3 Grid Assembly** (`src/stage3_lead_cropper.py`) | **Partly working** | Assembles 4x3 grid + `"Rhythm_Strip"`, but ignores `Rhythm_Strip_2`+ when multiple rhythm strips exist. |
| **Stage 4A: 1D Waveform Extraction & Measurements** (`src/stage4a_signal_model.py`) | **Partly working** | Runs end-to-end (evidenced by `outputs/*_caliper_proof.png` and `*_results.json`), but checks `k != "Rhythm_Strip"` instead of `startswith("Rhythm_Strip")`, so `Rhythm_Strip_2`+ would be treated as a 12-lead. |
| **Stage 4A: ConvNeXt-Tiny 6-Class Diagnosis** (`src/stage4a_signal_model.py`) | **Working** | Weights (`models/ecg_classifier_convnext.pt`) and thresholds (`models/optimal_thresholds.json`) present; outputs appear in `outputs/*_results.json`. |
| **Stage 4B: Multi-View Printed Telemetry OCR** (`src/stage4b_ocr_parser.py`) | **Working** | Outputs appear in `outputs/*_results.json`. |
| **Stage 5: Clinical Reconciliation** (`src/stage5_reconcile.py`) | **Working** | Outputs appear in `outputs/*_results.json`. |
| **Streamlit UI** (`app.py`) | **Not verified** | Code is complete; UI launch not run in this session. |
| **FastAPI Backend + SQLite** (`backend/main.py`, `backend/db.py`) | **Working** | `outputs/ecg_reports.db` (38.5 MB) and `outputs/*_results.json` generated. Live server not started in this session. |
| **Next.js Frontend** (`frontend/src/app/page.tsx`) | **Not verified** | Code is complete; `npm run dev` not run in this session. |

---

## 3. Folder Structure & Upload-to-Result Flow

### Folder Structure
- `src/` — 5-stage pipeline (`stage1_ingest_filter.py`, `orient.py`, `lead_detect.py`, `stage3_lead_cropper.py`, `stage4a_signal_model.py`, `stage4b_ocr_parser.py`, `stage5_reconcile.py`, `ocr_helper.py`).
- `backend/` — FastAPI server (`main.py`) and SQLite persistence (`db.py`).
- `frontend/` — Next.js 16 + React 19 + Tailwind CSS 4 UI (`src/app/page.tsx`, `src/components/LeadInspector.tsx`, `src/components/ZoomPanImage.tsx`).
- `models/` — Saved weights (`stage1_ecg_classifier.pt`, `stage2_orientation_classifier.pt`, `yolo_ecg_leads/weights/best.pt`, `ecg_classifier_convnext.pt`, `optimal_thresholds.json`).
- `data/` — Datasets (`raw_pdfs/`, `ptbxl_grids/`, `yolo_dataset/`, `stage1_cls/`, `ctmt_pages/`).
- `outputs/` — Generated `*_results.json`, `*_boxes.jpg`, `*_caliper_proof.png`, `*_grid_4x3.png`, and `ecg_reports.db`.

### Upload-to-Result Flow
1. **Upload & Render**: `app.py` or `backend/main.py` (`/api/analyze`) renders PDF pages at 300 DPI via PyMuPDF (`fitz`).
2. **Stage 1**: `is_blank_page` -> `is_ecg_page` (`src/stage1_ingest_filter.py`) filters out blank, form, and CTMT pages.
3. **Stage 2**: `auto_rotate_upright` (`src/orient.py`) rotates the page upright and deskews it.
4. **Stage 3**: `crop_and_assemble_grid` (`src/stage3_lead_cropper.py`) calls `detect_leads` (`src/lead_detect.py`) and builds the 4x3 grid.
5. **Stage 4B**: `parse_ecg_telemetry` (`src/stage4b_ocr_parser.py`) extracts printed header telemetry, paper speed, and gain.
6. **Stage 4A**: `compute_waveform_metrics` & `predict_ecg_class` (`src/stage4a_signal_model.py`) extract 1D intervals/ST deviations and run ConvNeXt-Tiny.
7. **Stage 5**: `reconcile_ecg_findings` (`src/stage5_reconcile.py`) cross-checks OCR vs. waveform vs. AI and saves results to `outputs/` and `outputs/ecg_reports.db`.

---

## 4. Tech Stack, Models & APIs

- **Backend / ML**: Python, PyMuPDF (`fitz`), OpenCV, NumPy (`<2.0`), SciPy, PyTorch, `timm`, Ultralytics YOLOv8n, RapidOCR (`rapidocr_onnxruntime`), FastAPI, Uvicorn, SQLite, Streamlit.
- **Frontend**: Next.js `16.5.1`, React `19.3.1`, TypeScript `^5`, Tailwind CSS `4.3.3`.
- **Models**:
  - `mobilenetv3_small_100` (`models/stage1_ecg_classifier.pt`): Stage 1 ECG vs. non-ECG binary classifier.
  - `YOLOv8n` (`models/yolo_ecg_leads/weights/best.pt`): 12-lead + rhythm strip bounding-box detector (mAP50 = `0.90854` at epoch 80 in `runs/detect/models/yolo_ecg_leads/results.csv`).
  - `ConvNeXt-Tiny` (`models/ecg_classifier_convnext.pt`, `models/optimal_thresholds.json`): 6-class ECG classifier (`NORM`, `MI`, `STTC`, `CD`, `HYP`, `ARR`).
  - `RapidOCR`: ONNX-based OCR for telemetry and text-strip filtering.
- **APIs (`backend/main.py`)**: `GET /api/health`, `GET /api/history`, `GET /api/history/{filename}`, `POST /api/analyze` (SSE stream), static `/outputs`.

---

## 5. How Printed Values Are Read by OCR (`src/stage4b_ocr_parser.py`)

`parse_ecg_telemetry()` generates 3 complementary image views (`_generate_ocr_views`):
1. **View 1**: CLAHE contrast-boosted grayscale (standard black/blue text).
2. **View 2**: Red-channel isolation (recovers text under red/purple/violet stamps).
3. **View 3**: Max-RGB with bright-saturation suppression (recovers text under blue/cyan stamps).

`_collect_spatial_tokens()` runs RapidOCR on the full view plus 2x Lanczos-upscaled connected text strips, deduplicates tokens, and normalizes common OCR misreads (`clean_ocr_text`: e.g., `ORS` -> `QRS`, `OTC` -> `QTc`, `bpn` -> `bpm`). Spatial regex matching (`_find_spatial_value`) extracts `heart_rate_bpm`, `pr_ms`, `qrs_ms`, `qt_ms`, `qtc_ms`, `axes_deg`, `rv5_sv1_mv`, `paper_speed_mms`, `chest_gain_scale`, `minnesota_codes`, and `machine_impression`.

---

## 6. Waveform Measurements & Cross-Checking

- **Waveform Extraction (`src/stage4a_signal_model.py`)**: `extract_1d_trace()` removes colored stamp ink via HSV masking + `cv2.inpaint`, subtracts a Gaussian-blurred background, computes column-wise intensity centroids, interpolates gaps, and applies a 3-tap median filter. `_detrend_baseline()` removes baseline wander (~0.55s median filter), and `_delineate_intervals()` detects R-peaks (`scipy.signal.find_peaks`) to compute HR, PR, QRS, QT, QTc (Bazett), and ST deviations (mm).
- **Cross-Checking (`src/stage5_reconcile.py`)**: `reconcile_ecg_findings()` compares `printed_hr` vs. `computed_hr` (flagging `MISMATCH_CHECK_SPEED` if `|diff| > 8` bpm), checks clinical thresholds (PR `<120` or `>200` ms, QRS `>120` ms, QTc `>455` ms, QRS axis `<-30` or `>90` deg, `RV5+SV1 > 3.5` mV), and compares the machine's printed impression against the ConvNeXt-Tiny prediction.

---

## 7. Setup, Run Commands & Environment Variables

### Run Commands
- **Streamlit UI**: `.\ecg_env\Scripts\streamlit.exe run app.py`
- **FastAPI Backend**: `.\ecg_env\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000`
- **Next.js Frontend**: `cd frontend && npm run dev`

### Environment Variables
- `NEXT_PUBLIC_API_URL` (optional, in `frontend/src/app/page.tsx`): Overrides the backend URL (defaults to `http://<hostname>:8000`).
- `YOLO_CONFIG_DIR` (optional, used in sandboxed runs): Sets Ultralytics config directory.

---

## 8. Test Results on Sample Reports

- **Lead Detection Batch Run (`data/raw_pdfs`, 63 PDFs / 63 pages)**:
  - `61` ECG pages, `0` blank, `2` non-ECG (`outputs/lead_detect_v3/summary.json`).
  - `1` page skipped rotation (one sample page).
  - `11` pages flagged `needs_review` (fewer than 12 leads, or any `corrected`/`estimated` lead, or skipped rotation).
  - `12-lead boxes`: `699` detected, `9` corrected, `5` estimated (`713` total).
  - `Rhythm strips`: `1` detected, `0` corrected, `51` estimated (`52` total).
- **Expected vs. Extracted OCR/Waveform Values**: **Not verified** (no ground-truth CSV exists for `data/raw_pdfs` in the repository).

---

## 9. Known Bugs & OCR Problems

- **Multiple Rhythm Strips in Stage 4A**: `src/stage4a_signal_model.py` checks `== "Rhythm_Strip"` / `!= "Rhythm_Strip"`, so `Rhythm_Strip_2`+ from `src/lead_detect.py` would be treated as a 12-lead.
- **Incomplete `requirements.txt`**: Lists `paddlepaddle==2.6.2` and `paddleocr>=2.8.1`, while `src/ocr_helper.py` uses `rapidocr_onnxruntime` (missing from `requirements.txt`, along with `torch`, `fastapi`, `uvicorn`, `pandas`, `scikit-learn`).
- **OCR Misreads**: `clean_ocr_text` in `src/stage4b_ocr_parser.py` explicitly patches common RapidOCR errors (`ORS` -> `QRS`, `OTC`/`QTo` -> `QTc`, `bpn`/`bpa`/`bom` -> `bpm`, `P.R.` -> `PR`).
- **Duplicate / Unused Code**: `auto_rotate_upright` exists in both `src/orient.py` (active) and `src/stage2_preprocess.py` (unused rotation).

---

## 10. What Is Left Before Deployment

- Update `src/stage4a_signal_model.py` and `src/stage3_lead_cropper.py` to handle `Rhythm_Strip_2`+ cleanly.
- Fix `requirements.txt` to match actual imports (`rapidocr_onnxruntime`, `torch`, `fastapi`, `uvicorn`, etc.).
- Add an automated test suite (`pytest`) with ground-truth assertions.
- Verify Streamlit (`app.py`), FastAPI (`backend/main.py`), and Next.js (`frontend/`) end-to-end in a live deployment environment.

---

## 11. What Differs from the Old `README.md`

The old `README.md` contained only a single title line (`# ECG-and-CTMT-Reports-Analysis-`) with no documentation, architecture, setup commands, model details, or status. `README_NEW.md` documents the full current system.
