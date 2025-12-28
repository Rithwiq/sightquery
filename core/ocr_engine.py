# ocr_engine.py
import cv2

class OCREngine:
    """
    On-demand OCR. Tries pytesseract first (requires brew tesseract),
    otherwise falls back to easyocr if installed.
    """
    def __init__(self):
        self.mode = None
        self.reader = None

        # Try pytesseract
        try:
            import pytesseract  # type: ignore
            self.pytesseract = pytesseract
            self.mode = "pytesseract"
            return
        except Exception:
            pass

        # Try easyocr
        try:
            import easyocr  # type: ignore
            self.reader = easyocr.Reader(["en"], gpu=False)
            self.mode = "easyocr"
        except Exception:
            self.mode = None

    def available(self) -> bool:
        return self.mode is not None

    def read(self, frame_bgr) -> str:
        if self.mode is None:
            return "OCR not available. Install: brew install tesseract && pip install pytesseract (recommended) OR pip install easyocr"

        # Light preprocessing
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 8)

        if self.mode == "pytesseract":
            txt = self.pytesseract.image_to_string(thr)
            return (txt or "").strip()

        # easyocr
        results = self.reader.readtext(thr)
        # results: list of (bbox, text, conf)
        texts = [t for (_, t, conf) in results if conf is None or conf > 0.25]
        return " ".join(texts).strip()