import os
import re
import json
import tempfile
import streamlit as st
import fitz
import cv2
import numpy as np
import pandas as pd

from src.stage1_ingest_filter import is_blank_page, is_ecg_page
from src.orient import auto_rotate_upright
from src.stage3_lead_cropper import crop_and_assemble_grid
from src.stage4a_signal_model import (
    compute_waveform_metrics,
    predict_ecg_class,
    draw_detected_leads_overlay,
    render_caliper_evidence_plot,
)
from src.stage4b_ocr_parser import parse_ecg_telemetry
from src.stage5_reconcile import reconcile_ecg_findings

st.set_page_config(page_title="12-Lead ECG Automated Interpretation", layout="wide")
st.title("Automated 12-Lead ECG Interpretation & Telemetry Verification")
st.caption("Path A Dual-Stream Pipeline • Optimized for 4 GB VRAM (RTX 3050)")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

uploaded_pdf = st.file_uploader("Upload Multi-Page Hospital Patient PDF", type=["pdf"])

if uploaded_pdf is not None:
    raw_stem = os.path.splitext(uploaded_pdf.name)[0]
    pdf_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
        tmp_pdf.write(uploaded_pdf.read())
        pdf_path = tmp_pdf.name

    doc = fitz.open(pdf_path)
    st.info(f"Loaded PDF **{uploaded_pdf.name}** with **{len(doc)}** page(s). Scanning for valid 12-lead ECGs...")

    all_pages_results = {
        "source_pdf": uploaded_pdf.name,
        "total_pages": len(doc),
        "ecg_reports": []
    }

    for page_idx in range(len(doc)):
        pix = doc[page_idx].get_pixmap(dpi=300)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if is_blank_page(gray):
            continue

        valid_ecg, reason = is_ecg_page(bgr)
        if not valid_ecg:
            st.warning(f"Page {page_idx + 1}: Skipped non-ECG document ({reason})")
            continue

        st.divider()
        st.subheader(f"Page {page_idx + 1} — 12-Lead ECG Report")

        # Stage 2: Auto-rotate upright while keeping crisp 300 DPI scan quality
        upright_bgr, rot_angle = auto_rotate_upright(bgr)
        if rot_angle is None:
            st.warning(f"Page {page_idx + 1} skipped — needs manual rotation.")
            continue

        with tempfile.TemporaryDirectory() as tmp_dir:
            upright_path = os.path.join(tmp_dir, "upright.png")
            cv2.imwrite(upright_path, upright_bgr)

            # Stage 3: Hybrid OCR + YOLOv8n Lead Detection & 4x3 Grid Assembly
            canvas_4x3, cropped_leads, raw_boxes = crop_and_assemble_grid(upright_path)
            if canvas_4x3 is None:
                st.warning(f"Page {page_idx + 1}: lead detection failed")
                continue

            # Stage 4B: Printed Header Telemetry OCR
            ocr_data = parse_ecg_telemetry(upright_path, lead_boxes=raw_boxes)

            # Stage 4A: 1D Signal Metrics + ConvNeXt-Tiny Classification + Visual Evidence
            wave_metrics = compute_waveform_metrics(
                cropped_leads,
                paper_speed_mms=ocr_data["paper_speed_mms"],
                chest_gain_scale=ocr_data["chest_gain_scale"]
            )
            ai_pred = predict_ecg_class(canvas_4x3)

            boxed_leads_bgr = draw_detected_leads_overlay(upright_bgr, cropped_leads)
            caliper_plot_bgr = render_caliper_evidence_plot(
                cropped_leads, paper_speed_mms=ocr_data["paper_speed_mms"]
            )

            boxed_out_path = os.path.join(OUTPUT_DIR, f"{pdf_stem}_p{page_idx + 1}_leads_boxed.png")
            cv2.imwrite(boxed_out_path, boxed_leads_bgr)

            caliper_out_path = os.path.join(OUTPUT_DIR, f"{pdf_stem}_p{page_idx + 1}_caliper_proof.png")
            if caliper_plot_bgr is not None:
                cv2.imwrite(caliper_out_path, caliper_plot_bgr)

            grid_out_path = os.path.join(OUTPUT_DIR, f"{pdf_stem}_p{page_idx + 1}_grid_4x3.png")
            if canvas_4x3 is not None:
                cv2.imwrite(grid_out_path, canvas_4x3)

            # Stage 5: Cross-Comparison & Clinical Reconciliation
            final_report = reconcile_ecg_findings(ocr_data, wave_metrics, ai_pred)
            final_report["page_number"] = page_idx + 1
            final_report["rotation_deg"] = rot_angle
            final_report["visual_evidence_files"] = {
                "annotated_leads_image": boxed_out_path,
                "waveform_caliper_image": caliper_out_path if caliper_plot_bgr is not None else None,
                "cleaned_4x3_grid_image": grid_out_path if canvas_4x3 is not None else None,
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
                    "bbox": [int(c) for c in (v.get("bbox") or v.get("box"))] if (v.get("bbox") or v.get("box")) is not None else None,
                }
                for k, v in sorted(cropped_leads.items())
            }

            all_pages_results["ecg_reports"].append(final_report)

            col1, col2 = st.columns([1.2, 1])
            with col1:
                import base64

                def _render_web_image(bgr_img, caption, max_width=1200):
                    h, w = bgr_img.shape[:2]
                    if w > max_width:
                        scale = max_width / w
                        bgr_img = cv2.resize(bgr_img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", bgr_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                        st.markdown(
                            f'<img src="data:image/jpeg;base64,{b64}" style="width:100%; max-width:650px; border-radius:4px;" />',
                            unsafe_allow_html=True,
                        )
                        st.caption(caption)

                if boxed_leads_bgr is not None:
                    _render_web_image(boxed_leads_bgr, f"Visual Evidence 1: Detected 12-Lead Bounding Boxes (Rotated {rot_angle}°)")

                if caliper_plot_bgr is not None:
                    _render_web_image(caliper_plot_bgr, "Visual Evidence 2: 1D Rhythm Caliper Proof (Red = R-peaks, Blue = ST J-point)")

                std_leads = [l for l in ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"] if l in cropped_leads]
                has_rhythm = "Rhythm_Strip" in cropped_leads
                st.success(f"Detected **{len(std_leads)} / 12** Standard Leads" + (" + **Rhythm Strip**" if has_rhythm else ""))
                st.caption("Identified Lead Labels: " + ", ".join([f"{k} ({v['conf']:.2f})" for k, v in sorted(cropped_leads.items())]))

            with col2:
                st.markdown("### Clinical Reconciliation Summary")
                st.metric("Consensus Status", final_report["ai_vs_machine_consensus"])

                st.markdown("#### 1. Printed (OCR) vs. Waveform-Computed Intervals")
                interval_df = pd.DataFrame([
                    {
                        "Parameter": "Heart Rate (bpm)",
                        "Printed (OCR)": ocr_data.get("heart_rate_bpm"),
                        "Waveform Computed": wave_metrics.get("computed_hr_bpm"),
                        "Reference Range": "60 - 100 bpm"
                    },
                    {
                        "Parameter": "PR Interval (ms)",
                        "Printed (OCR)": ocr_data.get("pr_ms"),
                        "Waveform Computed": wave_metrics.get("computed_pr_ms"),
                        "Reference Range": "120 - 200 ms"
                    },
                    {
                        "Parameter": "QRS Duration (ms)",
                        "Printed (OCR)": ocr_data.get("qrs_ms"),
                        "Waveform Computed": wave_metrics.get("computed_qrs_ms"),
                        "Reference Range": "< 120 ms"
                    },
                    {
                        "Parameter": "QT Interval (ms)",
                        "Printed (OCR)": ocr_data.get("qt_ms"),
                        "Waveform Computed": wave_metrics.get("computed_qt_ms"),
                        "Reference Range": "350 - 440 ms"
                    },
                    {
                        "Parameter": "QTc Bazett (ms)",
                        "Printed (OCR)": ocr_data.get("qtc_ms"),
                        "Waveform Computed": wave_metrics.get("computed_qtc_ms"),
                        "Reference Range": "< 450 ms (M) / 460 ms (F)"
                    },
                ])
                st.dataframe(interval_df, hide_index=True)
                st.caption(f"Axes (P / QRS / T): **{ocr_data['axes_deg']}** | Chest Gain Scale: **{ocr_data['chest_gain_scale']}x**")

                st.markdown("#### 2. Cross-Check & Clinical Flags")
                if final_report["clinical_interval_flags"]:
                    for flag in final_report["clinical_interval_flags"]:
                        st.error(flag)
                else:
                    st.success("All extracted intervals within normal clinical thresholds.")

                st.markdown("#### 3. Lead-Level Waveform Observations")
                if wave_metrics["lead_observations"]:
                    for obs in wave_metrics["lead_observations"]:
                        st.warning(obs)
                else:
                    st.info("No significant ST-segment deviations (>= 1.0 mm) detected.")

                st.markdown("#### 4. Full Structured JSON Output")
                st.json(final_report)

    out_json_path = os.path.join(OUTPUT_DIR, f"{pdf_stem}_results.json")
    json_str = json.dumps(all_pages_results, indent=2)
    with open(out_json_path, "w", encoding="utf-8") as f:
        f.write(json_str)

    st.divider()
    st.success(f"Saved complete computed report & visual evidence images to **`{OUTPUT_DIR}/`**")
    st.download_button(
        label="Download Complete JSON Results",
        data=json_str,
        file_name=f"{pdf_stem}_results.json",
        mime="application/json"
    )
