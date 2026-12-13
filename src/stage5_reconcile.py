# def reconcile_ecg_findings(ocr_telemetry, waveform_metrics, ai_prediction):
#     """
#     Cross-compares Printed OCR Telemetry against Waveform AI & 1D Pixel Measurements.
#     Returns clinical flags, discrepancies, and unified report JSON.
#     """
#     flags = []
#     comparisons = {}

#     # 1. Heart Rate Verification (Printed OCR vs Computed R-R Rhythm Strip)
#     printed_hr = ocr_telemetry.get("heart_rate_bpm")
#     computed_hr = waveform_metrics.get("computed_hr_bpm")

#     if printed_hr and computed_hr:
#         diff = abs(printed_hr - computed_hr)
#         status = "MATCH" if diff <= 6 else "MISMATCH_CHECK_SPEED"
#         comparisons["heart_rate"] = {
#             "printed_ocr_bpm": printed_hr,
#             "waveform_computed_bpm": computed_hr,
#             "status": status
#         }
#         if status != "MATCH":
#             flags.append(
#                 f"HR Discrepancy: Printed ({printed_hr} bpm) vs Waveform ({computed_hr} bpm) — verify 25 vs 50 mm/s speed."
#             )
#     else:
#         active_hr = printed_hr or computed_hr
#         comparisons["heart_rate"] = {
#             "effective_bpm": active_hr,
#             "source": "OCR" if printed_hr else "Waveform_Signal_Fallback"
#         }

#     # 2. Interval Clinical Thresholds
#     pr = ocr_telemetry.get("pr_ms")
#     if pr:
#         if pr < 120:
#             flags.append(f"Short PR Interval ({pr} ms < 120 ms)")
#         elif pr > 200:
#             flags.append(f"Prolonged PR / 1st-Degree AV Block ({pr} ms > 200 ms)")

#     qrs = ocr_telemetry.get("qrs_ms")
#     if qrs and qrs > 120:
#         flags.append(f"Wide QRS Complex ({qrs} ms > 120 ms) — evaluate for Bundle Branch Block")

#     qtc = ocr_telemetry.get("qtc_ms")
#     if qtc and qtc > 455:
#         flags.append(f"Prolonged QTc Interval ({qtc} ms > 455 ms)")

#     # 3. Electrical Axis Check
#     qrs_axis = ocr_telemetry.get("axes_deg", {}).get("QRS")
#     if qrs_axis is not None:
#         if qrs_axis < -30:
#             flags.append(f"Left Axis Deviation (QRS Axis: {qrs_axis}°)")
#         elif qrs_axis > 90:
#             flags.append(f"Right Axis Deviation (QRS Axis: {qrs_axis}°)")

#     # 4. Split-Gain Adjusted Voltage Check (LVH)
#     rv5_sv1 = ocr_telemetry.get("rv5_sv1_mv")
#     if rv5_sv1 and rv5_sv1 > 3.5:
#         flags.append(f"LVH Voltage Criteria Met (RV5 + SV1 = {rv5_sv1} mV > 3.5 mV)")

#     # 5. Machine Text vs Path A Waveform AI Consensus
#     machine_text = " ".join(ocr_telemetry.get("machine_impression", [])).lower()
#     ai_label = ai_prediction.get("primary_class", "NORM")

#     machine_is_normal = (
#         ("normal" in machine_text or "within normal limits" in machine_text)
#         and "abnormal" not in machine_text
#     )
#     ai_is_normal = (ai_label == "NORM")

#     if ocr_telemetry.get("header_status") != "FOUND":
#         consensus = "AI_WAVEFORM_ONLY (No Printed Header)"
#     elif machine_is_normal == ai_is_normal:
#         consensus = "CONSISTENT (Machine & AI Agree)"
#     else:
#         consensus = "CONFLICT_PRIORITY_REVIEW (Machine & AI Disagree)"
#         flags.append("Discrepancy between printed machine impression and waveform AI classifier.")

#     return {
#         "telemetry_comparison": comparisons,
#         "clinical_interval_flags": flags,
#         "ai_vs_machine_consensus": consensus,
#         "ai_prediction": ai_prediction,
#         "machine_printed_impression": ocr_telemetry.get("machine_impression", [])
#     }


def reconcile_ecg_findings(ocr_telemetry, waveform_metrics, ai_prediction):
    """
    Cross-compares Printed OCR Telemetry against Waveform AI & 1D Pixel Measurements
    across all hospital PDF layouts (with or without printed header telemetry).
    """
    flags = []
    comparisons = {}

    # 1. Heart Rate Verification (Printed OCR vs Computed R-R Rhythm Strip)
    printed_hr = ocr_telemetry.get("heart_rate_bpm")
    computed_hr = waveform_metrics.get("computed_hr_bpm")

    if printed_hr and computed_hr:
        diff = abs(printed_hr - computed_hr)
        status = "MATCH" if diff <= 8 else "MISMATCH_CHECK_SPEED"
        comparisons["heart_rate"] = {
            "printed_ocr_bpm": printed_hr,
            "waveform_computed_bpm": computed_hr,
            "status": status
        }
        if status != "MATCH":
            flags.append(
                f"HR Discrepancy: Printed ({printed_hr} bpm) vs Waveform ({computed_hr} bpm) — verify 25 vs 50 mm/s speed."
            )
    else:
        active_hr = printed_hr or computed_hr
        comparisons["heart_rate"] = {
            "effective_bpm": active_hr,
            "source": "OCR" if printed_hr else "Waveform_Signal_Fallback"
        }

    # 2. Interval Clinical Thresholds (Prefer Printed OCR, fallback to Waveform Signal)
    pr = ocr_telemetry.get("pr_ms") or waveform_metrics.get("computed_pr_ms")
    if pr:
        if pr < 120:
            flags.append(f"Short PR Interval ({pr} ms < 120 ms)")
        elif pr > 200:
            flags.append(f"Prolonged PR / 1st-Degree AV Block ({pr} ms > 200 ms)")

    qrs = ocr_telemetry.get("qrs_ms") or waveform_metrics.get("computed_qrs_ms")
    if qrs and qrs > 120:
        flags.append(f"Wide QRS Complex ({qrs} ms > 120 ms) — evaluate for Bundle Branch Block")

    qtc = ocr_telemetry.get("qtc_ms") or waveform_metrics.get("computed_qtc_ms")
    if qtc and qtc > 455:
        flags.append(f"Prolonged QTc Interval ({qtc} ms > 455 ms)")

    # 3. Electrical Axis Check
    qrs_axis = ocr_telemetry.get("axes_deg", {}).get("QRS")
    if qrs_axis is not None:
        if qrs_axis < -30:
            flags.append(f"Left Axis Deviation (QRS Axis: {qrs_axis}°)")
        elif qrs_axis > 90:
            flags.append(f"Right Axis Deviation (QRS Axis: {qrs_axis}°)")

    # 4. Split-Gain Adjusted Voltage Check (LVH)
    rv5_sv1 = ocr_telemetry.get("rv5_sv1_mv")
    if rv5_sv1 and rv5_sv1 > 3.5:
        flags.append(f"LVH Voltage Criteria Met (RV5 + SV1 = {rv5_sv1} mV > 3.5 mV)")

    # 5. Machine Text vs Path A Waveform AI Consensus
    machine_text = " ".join(ocr_telemetry.get("machine_impression", [])).lower()
    ai_label = ai_prediction.get("primary_class", "NORM")

    machine_is_borderline = "borderline" in machine_text
    machine_is_normal = (
        ("normal" in machine_text or "within normal limits" in machine_text)
        and "abnormal" not in machine_text
        and not machine_is_borderline
    )
    ai_is_normal = (ai_label == "NORM")

    if ocr_telemetry.get("header_status") != "FOUND" or not machine_text.strip():
        consensus = "AI_WAVEFORM_ONLY (No Printed Impression)"
    elif machine_is_borderline and ai_is_normal:
        consensus = "BORDERLINE_REVIEW (Machine Borderline / AI Normal)"
    elif machine_is_normal == ai_is_normal:
        consensus = "CONSISTENT (Machine & AI Agree)"
    else:
        consensus = "CONFLICT_PRIORITY_REVIEW (Machine & AI Disagree)"
        flags.append("Discrepancy between printed machine impression and waveform AI classifier.")

    return {
        "telemetry_comparison": comparisons,
        "clinical_interval_flags": flags,
        "ai_vs_machine_consensus": consensus,
        "ai_prediction": ai_prediction,
        "machine_printed_impression": ocr_telemetry.get("machine_impression", [])
    }
