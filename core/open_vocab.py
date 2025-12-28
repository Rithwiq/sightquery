# open_vocab.py
# Open-vocabulary classification over crops using OpenCLIP.
# Runs only when enabled and throttled.

from dataclasses import dataclass
import time
import torch
import numpy as np
import cv2

try:
    import open_clip
except Exception:
    open_clip = None

@dataclass
class IDResult:
    name: str
    score: float

class OpenVocabIdentifier:
    def __init__(self, labels: list[str], min_interval_s: float = 1.0, device: str | None = None):
        self.labels = labels
        self.min_interval_s = min_interval_s
        self.last_ts = 0.0

        self.available_ok = False
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

        if open_clip is None:
            return

        # light-ish model; good tradeoff
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.to(self.device)
        self.model.eval()

        with torch.no_grad():
            text = self.tokenizer([f"a photo of a {l}" for l in labels]).to(self.device)
            self.text_feat = self.model.encode_text(text)
            self.text_feat /= self.text_feat.norm(dim=-1, keepdim=True)

        self.available_ok = True

    def available(self) -> bool:
        return self.available_ok

    def identify(self, crop_bgr) -> IDResult | None:
        now = time.time()
        if not self.available_ok:
            return None
        if now - self.last_ts < self.min_interval_s:
            return None
        self.last_ts = now

        # BGR -> RGB
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        # to PIL-like tensor via preprocess expects PIL; we’ll do a minimal bridge
        import PIL.Image
        img = PIL.Image.fromarray(rgb)

        with torch.no_grad():
            image = self.preprocess(img).unsqueeze(0).to(self.device)
            img_feat = self.model.encode_image(image)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)

            sims = (img_feat @ self.text_feat.T).squeeze(0)
            best = int(torch.argmax(sims).item())
            score = float(torch.softmax(sims, dim=0)[best].item())

        return IDResult(name=self.labels[best], score=score)