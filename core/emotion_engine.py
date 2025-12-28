# emotion_engine.py
from dataclasses import dataclass

@dataclass
class EmotionResult:
    label: str
    score: float

class EmotionEngine:
    """
    Optional emotion inference.
    If FER isn't installed, returns None gracefully.
    """
    def __init__(self):
        self.ok = False
        self.detector = None
        try:
            from fer import FER  # type: ignore
            self.detector = FER(mtcnn=False)
            self.ok = True
        except Exception:
            self.ok = False

    def available(self) -> bool:
        return self.ok

    def predict(self, face_bgr) -> EmotionResult | None:
        if not self.ok or self.detector is None:
            return None

        # FER expects RGB
        import cv2
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        out = self.detector.top_emotion(rgb)
        if not out or out[0] is None:
            return None
        label, score = out
        return EmotionResult(label=str(label), score=float(score))