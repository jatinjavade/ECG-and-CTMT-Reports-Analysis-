from rapidocr_onnxruntime import RapidOCR

# Single shared OCR engine across all stages (loads in <0.5s, zero oneDNN crashes)
shared_ocr = RapidOCR()

def extract_ocr_results(img):
    """Returns list of (box, text, confidence) tuples."""
    result, _ = shared_ocr(img)
    if not result:
        return []
    return [(item[0], item[1], float(item[2])) for item in result]
