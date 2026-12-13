# # import re
# # import cv2
# # from src.ocr_helper import extract_ocr_results

# # def clean_ocr_text(raw_text):
# #     """Normalizes common ECG machine OCR misreads & dotted labels (P.R. -> PR, Q.R.S. -> QRS)."""
# #     text = re.sub(r"P\s*\.\s*R\s*\.?", "PR", raw_text, flags=re.IGNORECASE)
# #     text = re.sub(r"Q\s*\.\s*R\s*\.\s*S\s*\.?", "QRS", text, flags=re.IGNORECASE)
# #     text = text.replace("ORS", "QRS").replace("O-R-S", "QRS")
# #     text = text.replace("OTC", "QTc").replace("QTo", "QTc").replace("QTC", "QTc")
# #     text = text.replace("bpn", "bpm").replace("bpa", "bpm").replace("bom", "bpm")
# #     text = text.replace("mS", "ms").replace("mV", "mv")
# #     return text

# # def parse_ecg_telemetry(upright_img_path, lead_boxes=None):
# #     img = cv2.imread(upright_img_path)
# #     if img is None:
# #         return {}

# #     if lead_boxes:
# #         for (x1, y1, x2, y2) in lead_boxes:
# #             cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), -1)

# #     items = extract_ocr_results(img)
# #     lines = [clean_ocr_text(txt.strip()) for _, txt, _ in items]
# #     full_text = " | ".join(lines)

# #     # Allows spaces, colons, dashes, pipes '|', and dotted leader lines '........'
# #     # SEP = r"[\s:=\-\|\._]{0,20}"
# #     # Allows spaces, colons, dashes, pipes '|', and long dotted leader lines '................'
# #     SEP = r"[\s:=\-\|\._]{0,45}"

# #     telemetry = {
# #         "heart_rate_bpm": None,
# #         "pr_ms": None,
# #         "qrs_ms": None,
# #         "qt_ms": None,
# #         "qtc_ms": None,
# #         "axes_deg": {"P": None, "QRS": None, "T": None},
# #         "rv5_sv1_mv": None,
# #         "paper_speed_mms": 25,
# #         "chest_gain_scale": 1.0,
# #         "minnesota_codes": [],
# #         "machine_impression": [],
# #         "header_status": "FOUND"
# #     }

# #     # 1. Calibration & Split-Gain Detection
# #     if re.search(r"10\s*/\s*5\s*mm/mv|5\s*mm/mv", full_text, re.IGNORECASE):
# #         telemetry["chest_gain_scale"] = 2.0
# #     if re.search(r"50\s*mm/s", full_text, re.IGNORECASE) and not re.search(r"25\s*mm/s", full_text, re.IGNORECASE):
# #         telemetry["paper_speed_mms"] = 50

# #     # 2. Heart Rate
# #     hr_match = re.search(rf"(?:Heart\s*Rate|HR|Rate|Vent\s*Rate){SEP}(\d{{2,3}})", full_text, re.IGNORECASE)
# #     if not hr_match:
# #         hr_match = re.search(r"\b(\d{2,3})\s*bpm\b", full_text, re.IGNORECASE)
# #     if hr_match:
# #         telemetry["heart_rate_bpm"] = int(hr_match.group(1))

# #     # 3. PR Interval (ms)
# #     pr_match = re.search(rf"\b(?:PR(?:\s*Int(?:erval)?)?|P-R){SEP}(\d{{2,3}})\s*(?:ms)?", full_text, re.IGNORECASE)
# #     if pr_match:
# #         val = int(pr_match.group(1))
# #         if 60 <= val <= 400:
# #             telemetry["pr_ms"] = val

# #     # 4. QRS Duration (ms)
# #     qrs_match = re.search(rf"\b(?:QRS(?:\s*Dur(?:ation)?|D)?){SEP}(\d{{2,3}})\s*(?:ms)?", full_text, re.IGNORECASE)
# #     if qrs_match:
# #         val = int(qrs_match.group(1))
# #         if 40 <= val <= 250:
# #             telemetry["qrs_ms"] = val

# #         # 5. QT / QTc Intervals (ms) — handles 'QT/QTc .... 392 / 418', 'QT/QTcBaz', or separate lines
# #     qt_pair = re.search(
# #     rf"QT\s*[/\-]\s*QTc(?:Baz|F|B)?{SEP}(\d{{3}})\s*[/\-|\s]\s*(\d{{3}})",
# #     full_text, re.IGNORECASE
# # )

# #     if qt_pair:
# #         q1, q2 = int(qt_pair.group(1)), int(qt_pair.group(2))
# #         if 200 <= q1 <= 650 and 200 <= q2 <= 700:
# #             telemetry["qt_ms"] = q1
# #             telemetry["qtc_ms"] = q2
# #     else:
# #         qt_single = re.search(rf"\bQT(?:\s*Int(?:erval)?)?{SEP}(\d{{3}})\s*(?:ms)?", full_text, re.IGNORECASE)
# #         qtc_single = re.search(rf"\bQTc(?:Baz|B|F|Int)?{SEP}(\d{{3}})\s*(?:ms)?", full_text, re.IGNORECASE)
# #         if qt_single and 200 <= int(qt_single.group(1)) <= 650:
# #             telemetry["qt_ms"] = int(qt_single.group(1))
# #         if qtc_single and 200 <= int(qtc_single.group(1)) <= 700:
# #             telemetry["qtc_ms"] = int(qtc_single.group(1))

# #     # 6. P / QRS / T Axes (degrees)
# #     axes_triplet = re.search(
# #         rf"(?:P\s*/\s*QRS\s*/\s*T|P-R-T|P-QRS-T)(?:\s*axes|\s*axis)?{SEP}(-?\d{{1,3}})\s*[/\-]\s*(-?\d{{1,3}})\s*[/\-]\s*(-?\d{{1,3}})",
# #         full_text, re.IGNORECASE
# #     )
# #     if axes_triplet:
# #         telemetry["axes_deg"] = {
# #             "P": int(axes_triplet.group(1)),
# #             "QRS": int(axes_triplet.group(2)),
# #             "T": int(axes_triplet.group(3))
# #         }

# #     # 7. Voltage Sum RV5 + SV1 (mV)
# #     volt_match = re.search(rf"R\(?V5\)?\s*\+\s*S\(?V1\)?{SEP}(\d\.\d{{1,3}})", full_text, re.IGNORECASE)
# #     if volt_match:
# #         telemetry["rv5_sv1_mv"] = float(volt_match.group(1))

# #     # 8. Minnesota Codes
# #     telemetry["minnesota_codes"] = re.findall(r"\b\d-\d-\d(?:\([I,V1-6\s]+\))?", full_text)

# #     # 9. Machine Diagnostic Statements
# #     diagnostic_patterns = [
# #         r"(?:Normal\s+Sinus\s+Rhythm|Sinus\s+Rhythm|Sinus\s+Bradycardia|Sinus\s+Tachycardia|Sinus\s+Arrhythmia)",
# #         r"(?:Normal\s+ECG|Within\s+Normal\s+Limits|Borderline\s+ECG|Abnormal\s+ECG)",
# #         r"(?:Short\s+PR(?:\s+interval)?|Left\s+Axis\s+Deviation|Rightward\s+axis|Right\s+bundle\s+branch\s+block|Left\s+bundle\s+branch\s+block)",
# #         r"(?:Left\s+ventricular\s+hypertrophy|Left\s+atrial\s+enlargement|Low\s+voltage|Ventricular\s+bigeminy|Premature\s+Ventricular\s+Contraction)",
# #         r"(?:Minimal\s+ST\s+elevation|Anterior\s+infarct|Acute\s+MI|T\s+wave\s+abnormality|Early\s+repol)"
# #     ]
# #     for pat in diagnostic_patterns:
# #         for match in re.findall(pat, full_text, re.IGNORECASE):
# #             if match not in telemetry["machine_impression"]:
# #                 telemetry["machine_impression"].append(match)

# #     if all(v is None for v in [telemetry["heart_rate_bpm"], telemetry["pr_ms"], telemetry["qrs_ms"], telemetry["qtc_ms"]]):
# #         telemetry["header_status"] = "NO_PRINTED_HEADER (Use Waveform Signal Fallback)"

# #     return telemetry

# import re
# import cv2
# from src.ocr_helper import extract_ocr_results

# def clean_ocr_text(raw_text):
#     """Normalizes common ECG machine OCR misreads & dotted labels (P.R. -> PR, Q.R.S. -> QRS)."""
#     text = re.sub(r"P\s*\.\s*R\s*\.?", "PR", raw_text, flags=re.IGNORECASE)
#     text = re.sub(r"Q\s*\.\s*R\s*\.\s*S\s*\.?", "QRS", text, flags=re.IGNORECASE)
#     text = text.replace("ORS", "QRS").replace("O-R-S", "QRS")
#     text = text.replace("OTC", "QTc").replace("QTo", "QTc").replace("QTC", "QTc")
#     text = text.replace("bpn", "bpm").replace("bpa", "bpm").replace("bom", "bpm")
#     text = text.replace("mS", "ms").replace("mV", "mv")
#     return text

# def parse_ecg_telemetry(upright_img_path, lead_boxes=None):
#     img = cv2.imread(upright_img_path)
#     if img is None:
#         return {}

#     if lead_boxes:
#         for (x1, y1, x2, y2) in lead_boxes:
#             cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), -1)

#     items = extract_ocr_results(img)
#     lines = [clean_ocr_text(txt.strip()) for _, txt, _ in items]
#     full_text = " | ".join(lines)

#     # Allows spaces, colons, dashes, pipes '|', parentheses, and long dotted leader lines
#     SEP = r"[\s:=\-\|\._\(\)]{0,45}"
#     MID_SEP = r"[\s/\\,\-\|]{1,8}"

#     telemetry = {
#         "heart_rate_bpm": None,
#         "pr_ms": None,
#         "qrs_ms": None,
#         "qt_ms": None,
#         "qtc_ms": None,
#         "axes_deg": {"P": None, "QRS": None, "T": None},
#         "rv5_sv1_mv": None,
#         "paper_speed_mms": 25,
#         "chest_gain_scale": 1.0,
#         "minnesota_codes": [],
#         "machine_impression": [],
#         "header_status": "FOUND"
#     }

#     # 1. Calibration & Split-Gain Detection
#     if re.search(r"10\s*/\s*5\s*mm/mv|5\s*mm/mv", full_text, re.IGNORECASE):
#         telemetry["chest_gain_scale"] = 2.0
#     if re.search(r"50\s*mm/s", full_text, re.IGNORECASE) and not re.search(r"25\s*mm/s", full_text, re.IGNORECASE):
#         telemetry["paper_speed_mms"] = 50

#     # 2. Heart Rate
#     hr_match = re.search(rf"(?:Heart\s*Rate|HR|Rate|Vent\.?\s*Rate){SEP}(\d{{2,3}})", full_text, re.IGNORECASE)
#     if not hr_match:
#         hr_match = re.search(r"\b(\d{2,3})\s*bpm\b", full_text, re.IGNORECASE)
#     if hr_match:
#         telemetry["heart_rate_bpm"] = int(hr_match.group(1))

#     # 3. PR Interval (ms)
#     pr_match = re.search(rf"\b(?:PR(?:\s*Int(?:erval)?)?|P-R){SEP}(\d{{2,3}})\s*(?:ms)?", full_text, re.IGNORECASE)
#     if pr_match:
#         val = int(pr_match.group(1))
#         if 60 <= val <= 400:
#             telemetry["pr_ms"] = val

#     # 4. QRS Duration (ms)
#     qrs_match = re.search(rf"\b(?:QRS(?:\s*Dur(?:ation)?|D)?){SEP}(\d{{2,3}})\s*(?:ms)?", full_text, re.IGNORECASE)
#     if qrs_match:
#         val = int(qrs_match.group(1))
#         if 40 <= val <= 250:
#             telemetry["qrs_ms"] = val

#     # 5. QT / QTc Intervals (ms) — handles 'QT/QTc .... 392 / 418', 'QT/QTcBaz | 392 | 418', 'QTc(B)', or separate lines
#     qt_pair = re.search(
#         rf"QT\s*[/\\\-]\s*QTc(?:\s*\(?Baz\)?|\s*\(?B\)?|\s*\(?F\)?)?{SEP}(\d{{3}})\s*(?:ms)?{MID_SEP}(\d{{3}})\s*(?:ms)?",
#         full_text, re.IGNORECASE
#     )
#     if qt_pair:
#         q1, q2 = int(qt_pair.group(1)), int(qt_pair.group(2))
#         if 200 <= q1 <= 650 and 200 <= q2 <= 700:
#             telemetry["qt_ms"] = q1
#             telemetry["qtc_ms"] = q2
#     else:
#         qt_single = re.search(rf"\bQT(?:\s*Int(?:erval)?)?{SEP}(\d{{3}})\s*(?:ms)?", full_text, re.IGNORECASE)
#         qtc_single = re.search(rf"\bQTc(?:\s*\(?Baz\)?|\s*\(?B\)?|\s*\(?F\)?|Int)?{SEP}(\d{{3}})\s*(?:ms)?", full_text, re.IGNORECASE)
#         if qt_single and 200 <= int(qt_single.group(1)) <= 650:
#             telemetry["qt_ms"] = int(qt_single.group(1))
#         if qtc_single and 200 <= int(qtc_single.group(1)) <= 700:
#             telemetry["qtc_ms"] = int(qtc_single.group(1))

#     # 6. P / QRS / T Axes (degrees)
#     axes_triplet = re.search(
#         rf"(?:P\s*/\s*QRS\s*/\s*T|P-R-T|P-QRS-T)(?:\s*axes|\s*axis)?{SEP}(-?\d{{1,3}}){MID_SEP}(-?\d{{1,3}}){MID_SEP}(-?\d{{1,3}})",
#         full_text, re.IGNORECASE
#     )
#     if axes_triplet:
#         telemetry["axes_deg"] = {
#             "P": int(axes_triplet.group(1)),
#             "QRS": int(axes_triplet.group(2)),
#             "T": int(axes_triplet.group(3))
#         }

#     # 7. Voltage Sum RV5 + SV1 (mV)
#     volt_match = re.search(rf"R\(?V5\)?\s*\+\s*S\(?V1\)?{SEP}(\d\.\d{{1,3}})", full_text, re.IGNORECASE)
#     if volt_match:
#         telemetry["rv5_sv1_mv"] = float(volt_match.group(1))

#     # 8. Minnesota Codes
#     telemetry["minnesota_codes"] = re.findall(r"\b\d-\d-\d(?:\([I,V1-6\s]+\))?", full_text)

#     # 9. Machine Diagnostic Statements
#     diagnostic_patterns = [
#         r"(?:Normal\s+Sinus\s+Rhythm|Sinus\s+Rhythm|Sinus\s+Bradycardia|Sinus\s+Tachycardia|Sinus\s+Arrhythmia)",
#         r"(?:Normal\s+ECG|Within\s+Normal\s+Limits|Borderline\s+ECG|Abnormal\s+ECG)",
#         r"(?:Short\s+PR(?:\s+interval)?|Left\s+Axis\s+Deviation|Rightward\s+axis|Right\s+bundle\s+branch\s+block|Left\s+bundle\s+branch\s+block)",
#         r"(?:Left\s+ventricular\s+hypertrophy|Left\s+atrial\s+enlargement|Low\s+voltage|Ventricular\s+bigeminy|Premature\s+Ventricular\s+Contraction)",
#         r"(?:Minimal\s+ST\s+elevation|Anterior\s+infarct|Acute\s+MI|T\s+wave\s+abnormality|Early\s+repol)"
#     ]
#     for pat in diagnostic_patterns:
#         for match in re.findall(pat, full_text, re.IGNORECASE):
#             if match not in telemetry["machine_impression"]:
#                 telemetry["machine_impression"].append(match)

#     if all(v is None for v in [telemetry["heart_rate_bpm"], telemetry["pr_ms"], telemetry["qrs_ms"], telemetry["qtc_ms"]]):
#         telemetry["header_status"] = "NO_PRINTED_HEADER (Use Waveform Signal Fallback)"

#     return telemetry


import re
import cv2
from src.ocr_helper import extract_ocr_results

def clean_ocr_text(raw_text):
    """Normalizes common ECG machine OCR misreads & dotted labels."""
    text = re.sub(r"P\s*\.\s*R\s*\.?", "PR", raw_text, flags=re.IGNORECASE)
    text = re.sub(r"Q\s*\.\s*R\s*\.\s*S\s*\.?", "QRS", text, flags=re.IGNORECASE)
    text = text.replace("ORS", "QRS").replace("O-R-S", "QRS")
    text = text.replace("OTC", "QTc").replace("QTo", "QTc").replace("QTC", "QTc")
    text = text.replace("ΟΤ", "QT")  # Greek Omicron/Tau OCR misread
    text = text.replace("bpn", "bpm").replace("bpa", "bpm").replace("bom", "bpm")
    text = text.replace("mS", "ms").replace("mV", "mv")
    return text

def parse_ecg_telemetry(upright_img_path, lead_boxes=None):
    img = cv2.imread(upright_img_path)
    if img is None:
        return {}

    if lead_boxes:
        for (x1, y1, x2, y2) in lead_boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), -1)

    items = extract_ocr_results(img)
    lines = [clean_ocr_text(txt.strip()) for _, txt, _ in items]
    full_text = " | ".join(lines)

    # Allows optional unit ('ms', 'bpm', 'deg', 'mv') + separators between label and value
    SEP = r"(?:[\s:=\-\|\._\(\)]{0,25}(?:ms|bpm|deg|degrees|mv)?[\s:=\-\|\._\(\)]{0,25})"
    MID_SEP = r"[\s/\\,\-\|]{1,10}"

    telemetry = {
        "heart_rate_bpm": None,
        "pr_ms": None,
        "qrs_ms": None,
        "qt_ms": None,
        "qtc_ms": None,
        "axes_deg": {"P": None, "QRS": None, "T": None},
        "rv5_sv1_mv": None,
        "paper_speed_mms": 25,
        "chest_gain_scale": 1.0,
        "minnesota_codes": [],
        "machine_impression": [],
        "header_status": "FOUND"
    }

    # 1. Calibration & Split-Gain Detection
    if re.search(r"10\s*/\s*5\s*mm/mv|5\s*mm/mv", full_text, re.IGNORECASE):
        telemetry["chest_gain_scale"] = 2.0
    if re.search(r"50\s*mm/s", full_text, re.IGNORECASE) and not re.search(r"25\s*mm/s", full_text, re.IGNORECASE):
        telemetry["paper_speed_mms"] = 50

    # 2. Heart Rate (handles 'HR : 84 bpm', 'HR | bpm: 68', '68 bpm')
    hr_match = re.search(rf"(?:Heart\s*Rate|HR|Vent\.?\s*Rate){SEP}(\d{{2,3}})", full_text, re.IGNORECASE)
    if not hr_match:
        hr_match = re.search(r"\b(\d{2,3})\s*bpm\b", full_text, re.IGNORECASE)
    if hr_match:
        val = int(hr_match.group(1))
        if 25 <= val <= 250:
            telemetry["heart_rate_bpm"] = val

    # 3. PR Interval (ms) (handles 'PR:149', 'PR Interval | ms : 164', 'PR | 106 ms')
    pr_match = re.search(rf"\b(?:PR(?:\s*Int(?:erval)?)?|P-R){SEP}(\d{{2,3}})\s*(?:ms)?", full_text, re.IGNORECASE)
    if pr_match:
        val = int(pr_match.group(1))
        if 60 <= val <= 400:
            telemetry["pr_ms"] = val

    # 4. QRS Duration (ms) (handles 'QRS: 116', 'QRS Duration | ms : 79', 'QRS | 82 ms')
    qrs_match = re.search(rf"\b(?:QRS(?:\s*Dur(?:ation)?|D)?){SEP}(\d{{2,3}})\s*(?:ms)?", full_text, re.IGNORECASE)
    if qrs_match:
        val = int(qrs_match.group(1))
        if 40 <= val <= 250:
            telemetry["qrs_ms"] = val

    # 5. QT / QTc Intervals (ms) — handles 'QT/QTcBaz | 382/406 ms', 'QT/QTc | ms : 409/434', 'QT:395, QTc:470'
    qt_pair = re.search(
        rf"QT\s*[/\\\-]\s*QTc(?:\s*\(?Baz\)?|\s*\(?B\)?|\s*\(?F\)?)?{SEP}(\d{{3}})\s*(?:ms)?{MID_SEP}(\d{{3}})\s*(?:ms)?",
        full_text, re.IGNORECASE
    )
    if qt_pair:
        q1, q2 = int(qt_pair.group(1)), int(qt_pair.group(2))
        if 200 <= q1 <= 650 and 200 <= q2 <= 700:
            telemetry["qt_ms"] = q1
            telemetry["qtc_ms"] = q2
    else:
        qt_single = re.search(rf"\bQT(?:\s*Int(?:erval)?)?{SEP}(\d{{3}})\s*(?:ms)?", full_text, re.IGNORECASE)
        qtc_single = re.search(rf"\bQTc(?:\s*\(?Baz\)?|\s*\(?B\)?|\s*\(?F\)?|Int)?{SEP}(\d{{3}})\s*(?:ms)?", full_text, re.IGNORECASE)
        if qt_single and 200 <= int(qt_single.group(1)) <= 650:
            telemetry["qt_ms"] = int(qt_single.group(1))
        if qtc_single and 200 <= int(qtc_single.group(1)) <= 700:
            telemetry["qtc_ms"] = int(qtc_single.group(1))

    # 6. P / QRS / T Axes (handles triplet '52/93/51', decimals '67.9/55.7/52.4', AND vertical 'P: 50 | QRS: 10 | T: 9')
    axes_triplet = re.search(
        rf"(?:P\s*/\s*QRS\s*/\s*T|P-R-T|P-QRS-T)(?:\s*axes|\s*axis)?{SEP}(-?\d{{1,3}}(?:\.\d+)?){MID_SEP}(-?\d{{1,3}}(?:\.\d+)?){MID_SEP}(-?\d{{1,3}}(?:\.\d+)?)",
        full_text, re.IGNORECASE
    )
    if axes_triplet:
        telemetry["axes_deg"] = {
            "P": int(round(float(axes_triplet.group(1)))),
            "QRS": int(round(float(axes_triplet.group(2)))),
            "T": int(round(float(axes_triplet.group(3))))
        }
    else:
        # Vertical stacked axes fallback ('Axes (deg) | P: 50 | QRS: 10 | T: 9')
        ax_block = re.search(r"Axes?\s*\(?deg\)?(.{0,90})", full_text, re.IGNORECASE)
        if ax_block:
            sub = ax_block.group(1)
            p_ax = re.search(r"\bP\s*[:=]\s*(-?\d{1,3})", sub, re.IGNORECASE)
            qrs_ax = re.search(r"\bQRS\s*[:=]\s*(-?\d{1,3})", sub, re.IGNORECASE)
            t_ax = re.search(r"\bT\s*[:=]\s*(-?\d{1,3})", sub, re.IGNORECASE)
            if p_ax:
                telemetry["axes_deg"]["P"] = int(p_ax.group(1))
            if qrs_ax:
                telemetry["axes_deg"]["QRS"] = int(qrs_ax.group(1))
            if t_ax:
                telemetry["axes_deg"]["T"] = int(t_ax.group(1))

    # 7. Voltage Sum RV5 + SV1 (mV) (handles 'R(V5)+S(V1) | mV: 2.14')
    volt_match = re.search(rf"R\(?V5\)?\s*\+\s*S\(?V1\)?{SEP}(\d\.\d{{1,3}})", full_text, re.IGNORECASE)
    if volt_match:
        telemetry["rv5_sv1_mv"] = float(volt_match.group(1))

    # 8. Minnesota Codes
    telemetry["minnesota_codes"] = re.findall(r"\b\d-\d-\d(?:\([I,V1-6\s]+\))?", full_text)

    # 9. Machine Diagnostic Statements
    diagnostic_patterns = [
        r"(?:Normal\s+Sinus\s+Rhythm|Sinus\s+Rhythm|Sinus\s+Bradycardia|Sinus\s+Tachycardia|Sinus\s+Arrhythmia)",
        r"(?:Normal\s+ECG|Within\s+Normal\s+Limits|Borderline\s+ECG|Abnormal\s+ECG)",
        r"(?:Short\s+PR(?:\s+interval)?|Left\s+Axis\s+Deviation|Rightward\s+axis|Right\s+bundle\s+branch\s+block|Left\s+bundle\s+branch\s+block)",
        r"(?:Left\s+ventricular\s+hypertrophy|Left\s+atrial\s+enlargement|Low\s+voltage|Ventricular\s+bigeminy|Premature\s+Ventricular\s+Contraction)",
        r"(?:Minimal\s+ST\s+elevation|Anterior\s+infarct|Acute\s+MI|T\s+wave\s+abnormality|Early\s+repol)",
        r"(?:Cardiac\s+electric\s+axis\s+normal)"
    ]
    for pat in diagnostic_patterns:
        for match in re.findall(pat, full_text, re.IGNORECASE):
            if match not in telemetry["machine_impression"]:
                telemetry["machine_impression"].append(match)

    if all(v is None for v in [telemetry["heart_rate_bpm"], telemetry["pr_ms"], telemetry["qrs_ms"], telemetry["qtc_ms"]]):
        telemetry["header_status"] = "NO_PRINTED_HEADER (Use Waveform Signal Fallback)"

    return telemetry
