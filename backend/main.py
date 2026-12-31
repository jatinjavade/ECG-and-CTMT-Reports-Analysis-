import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import AsyncGenerator

import cv2
import fitz
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.db import delete_report_by_filename, get_report_by_filename, init_db, list_reports, save_report
from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.orient import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid
from src.stage4a_signal_model import (
    compute_waveform_metrics,
    draw_detected_leads_overlay,
    predict_ecg_class,
    render_caliper_evidence_plot,
)
from src.stage4b_ocr_parser import parse_ecg_telemetry
from src.stage5_reconcile import reconcile_ecg_findings


def _extract_pages(file_bytes: bytes, filename: str) -> list:
    pages = []
    if filename.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            pages.append(bgr)
    else:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            pages.append(bgr)
    return pages

OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="12-Lead ECG Automated Interpretation API")
init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/history")
def list_history():
    db_reports = list_reports()
    known = {r["filename"] for r in db_reports}
    for path in sorted(OUTPUT_DIR.glob("*_results.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.name in known:
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            first_page = (data.get("ecg_reports") or [{}])[0]
            db_reports.append({
                "filename": path.name,
                "source_file": data.get("source_file", path.stem),
                "pages_count": len(data.get("ecg_reports") or []),
                "primary_diagnosis": first_page.get("primary_diagnosis") or first_page.get("ai_prediction", {}).get("label"),
                "consensus": first_page.get("ai_vs_machine_consensus"),
                "modified_ts": path.stat().st_mtime,
            })
        except Exception:
            continue
    return {"reports": db_reports}


def _normalize_report_urls(data: dict) -> dict:
    for page in data.get("ecg_reports") or []:
        if not page.get("visual_evidence_urls") and page.get("visual_evidence_files"):
            files = page["visual_evidence_files"]
            def _to_url(p: str | None) -> str | None:
                if not p:
                    return None
                return f"/outputs/{Path(p).name}"
            page["visual_evidence_urls"] = {
                "annotated_leads_image": _to_url(files.get("annotated_leads_image")),
                "waveform_caliper_image": _to_url(files.get("waveform_caliper_image")),
                "lead_crops": {},
            }
    return data


@app.get("/api/history/{filename}")
def get_history_report(filename: str):
    safe_name = Path(filename).name
    db_data = get_report_by_filename(safe_name)
    if db_data is not None:
        return _normalize_report_urls(db_data)
    target = OUTPUT_DIR / safe_name
    if not target.exists() or not safe_name.endswith("_results.json"):
        raise HTTPException(status_code=404, detail="Report not found")
    with open(target, "r", encoding="utf-8") as f:
        return _normalize_report_urls(json.load(f))


@app.delete("/api/history/{filename}")
def delete_history_report(filename: str):
    safe_name = Path(filename).name
    deleted_db = delete_report_by_filename(safe_name)
    target = OUTPUT_DIR / safe_name
    deleted_file = False
    if target.exists() and safe_name.endswith("_results.json"):
        target.unlink()
        deleted_file = True
    if not deleted_db and not deleted_file:
        raise HTTPException(status_code=404, detail="Report not found")
    return {"status": "deleted", "filename": safe_name}


@app.post("/api/analyze")
async def analyze_ecg(file: UploadFile = File(...)):
    file_bytes = await file.read()
    filename = file.filename or f"upload_{uuid.uuid4().hex[:8]}.png"
    stem = Path(filename).stem

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            yield _sse("progress", {"stage": 1, "message": "Ingesting and filtering pages..."})
            pages = _extract_pages(file_bytes, filename)
            if not pages:
                yield _sse("error", {"message": "Could not extract any pages from the uploaded file."})
                return

            all_pages_results = {"source_file": filename, "ecg_reports": []}
            db_images: list[dict] = []

            for page_idx, bgr in enumerate(pages):
                if bgr is None or is_blank_page(bgr):
                    continue
                valid_ecg, reason = is_ecg_page(bgr)
                if not valid_ecg:
                    yield _sse("progress", {"stage": 1, "message": f"Page {page_idx + 1} skipped ({reason})"})
                    continue

                yield _sse("progress", {"stage": 2, "message": f"Page {page_idx + 1}: Auto-rotating upright..."})
                upright_bgr, rot_angle = auto_rotate_upright(bgr)
                if rot_angle is None:
                    yield _sse("progress", {"stage": 2, "message": f"Page {page_idx + 1} skipped — needs manual rotation."})
                    continue
                img_h, img_w = upright_bgr.shape[:2]

                with tempfile.TemporaryDirectory() as tmp_dir:
                    upright_path = os.path.join(tmp_dir, "upright.png")
                    cv2.imwrite(upright_path, upright_bgr)

                    yield _sse("progress", {"stage": 3, "message": f"Page {page_idx + 1}: Detecting 12 leads with YOLOv8n..."})
                    canvas_4x3, cropped_leads, raw_boxes = crop_and_assemble_grid(upright_path)
                    if canvas_4x3 is None:
                        yield _sse("progress", {"stage": 3, "message": f"Page {page_idx + 1}: lead detection failed"})
                        continue

                    yield _sse("progress", {"stage": 4, "message": f"Page {page_idx + 1}: Running OCR telemetry & 1D signal analysis..."})
                    ocr_data = parse_ecg_telemetry(upright_path, lead_boxes=raw_boxes)
                    wave_metrics = compute_waveform_metrics(
                        cropped_leads,
                        paper_speed_mms=ocr_data["paper_speed_mms"],
                        chest_gain_scale=ocr_data["chest_gain_scale"],
                    )
                    ai_pred = predict_ecg_class(canvas_4x3)

                    boxed_leads_bgr = draw_detected_leads_overlay(upright_bgr, cropped_leads)
                    caliper_plot_bgr = render_caliper_evidence_plot(
                        cropped_leads, paper_speed_mms=ocr_data["paper_speed_mms"]
                    )

                    boxed_name = f"{stem}_p{page_idx + 1}_leads_boxed.jpg"
                    boxed_path = OUTPUT_DIR / boxed_name
                    cv2.imwrite(str(boxed_path), boxed_leads_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    db_images.append({
                        "page_number": page_idx + 1,
                        "image_type": "annotated_leads",
                        "file_path": f"/outputs/{boxed_name}",
                        "image_bytes": boxed_path.read_bytes(),
                    })

                    caliper_name = f"{stem}_p{page_idx + 1}_caliper_proof.png"
                    caliper_url = None
                    if caliper_plot_bgr is not None:
                        caliper_path = OUTPUT_DIR / caliper_name
                        cv2.imwrite(str(caliper_path), caliper_plot_bgr)
                        caliper_url = f"/outputs/{caliper_name}"
                        db_images.append({
                            "page_number": page_idx + 1,
                            "image_type": "caliper_proof",
                            "file_path": caliper_url,
                            "image_bytes": caliper_path.read_bytes(),
                        })

                    grid_name = f"{stem}_p{page_idx + 1}_grid_4x3.png"
                    if canvas_4x3 is not None:
                        grid_path = OUTPUT_DIR / grid_name
                        cv2.imwrite(str(grid_path), canvas_4x3)
                        db_images.append({
                            "page_number": page_idx + 1,
                            "image_type": "grid_4x3",
                            "file_path": f"/outputs/{grid_name}",
                            "image_bytes": grid_path.read_bytes(),
                        })

                    lead_crops_urls = {}
                    for lead_name, lead_info in cropped_leads.items():
                        crop_img = lead_info.get("crop")
                        if crop_img is not None:
                            crop_file = f"{stem}_p{page_idx + 1}_lead_{lead_name}.jpg"
                            crop_path = OUTPUT_DIR / crop_file
                            cv2.imwrite(str(crop_path), crop_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                            lead_crops_urls[lead_name] = f"/outputs/{crop_file}"
                            db_images.append({
                                "page_number": page_idx + 1,
                                "image_type": "lead_crop",
                                "lead_name": lead_name,
                                "file_path": f"/outputs/{crop_file}",
                                "image_bytes": crop_path.read_bytes(),
                            })

                    yield _sse("progress", {"stage": 5, "message": f"Page {page_idx + 1}: Reconciling clinical findings..."})
                    final_report = reconcile_ecg_findings(ocr_data, wave_metrics, ai_pred)
                    final_report["page_number"] = page_idx + 1
                    final_report["rotation_deg"] = rot_angle
                    final_report["image_dimensions"] = {"width": img_w, "height": img_h}
                    final_report["visual_evidence_urls"] = {
                        "annotated_leads_image": f"/outputs/{boxed_name}",
                        "waveform_caliper_image": caliper_url,
                        "lead_crops": lead_crops_urls,
                    }
                    final_report["printed_ocr_telemetry"] = {
                        "heart_rate_bpm": ocr_data.get("heart_rate_bpm"),
                        "pr_ms": ocr_data.get("pr_ms"),
                        "qrs_ms": ocr_data.get("qrs_ms"),
                        "qt_ms": ocr_data.get("qt_ms"),
                        "qtc_ms": ocr_data.get("qtc_ms"),
                        "axes_deg": ocr_data.get("axes_deg"),
                        "rv5_sv1_mv": ocr_data.get("rv5_sv1_mv"),
                        "paper_speed_mms": ocr_data.get("paper_speed_mms"),
                        "chest_gain_scale": ocr_data.get("chest_gain_scale"),
                        "minnesota_codes": ocr_data.get("minnesota_codes"),
                    }
                    final_report["waveform_computed_intervals"] = {
                        "hr_bpm": wave_metrics.get("computed_hr_bpm"),
                        "pr_ms": wave_metrics.get("computed_pr_ms"),
                        "qrs_ms": wave_metrics.get("computed_qrs_ms"),
                        "qt_ms": wave_metrics.get("computed_qt_ms"),
                        "qtc_ms": wave_metrics.get("computed_qtc_ms"),
                    }
                    final_report["lead_st_deviations_mm"] = wave_metrics.get("lead_st_deviations_mm", {})
                    final_report["lead_observations"] = wave_metrics.get("lead_observations", [])
                    final_report["detected_leads"] = {
                        k: {
                            "source": v.get("source", "YOLOv8n"),
                            "conf": round(float(v["conf"]), 3),
                            "bbox": [int(c) for c in (v.get("bbox") or v.get("box"))]
                            if (v.get("bbox") or v.get("box")) is not None
                            else None,
                        }
                        for k, v in sorted(cropped_leads.items())
                    }

                    all_pages_results["ecg_reports"].append(final_report)

            json_out_path = OUTPUT_DIR / f"{stem}_results.json"
            with open(json_out_path, "w", encoding="utf-8") as f:
                json.dump(all_pages_results, f, indent=2)

            save_report(filename, json_out_path.name, all_pages_results, db_images)

            yield _sse("complete", {
                "report": all_pages_results,
                "report_filename": json_out_path.name,
            })
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")
