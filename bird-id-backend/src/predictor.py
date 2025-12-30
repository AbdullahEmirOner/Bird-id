# src/predictor.py
from __future__ import annotations
from typing import Tuple, List
from PIL import Image
import math, re

from .model_loader import BirdModel
from .utils import topk_from_logits  # sadece topk_from_logits import et

# Lokal normalize (utils.py'ye bağlı olmadan çalışsın)
def normalize_label(label: str) -> str:
    """
    '003.Sooty_Albatross' -> 'Sooty Albatross'
    '1 Black_footed_Albatross' -> 'Black footed Albatross'
    'Black/footed-Albatross' -> 'Black footed Albatross'
    """
    if not isinstance(label, str):
        return str(label)
    s = label.strip()
    s = re.sub(r"^\s*\d+\s*[\.\-_]?\s*", "", s)  # baştaki sayısal prefix
    s = s.replace("_", " ").replace("-", " ").replace("/", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s[:1].upper() + s[1:]

class Predictor:
    """
    Model çıktısını alır, en iyi (best) tahmin ile top-k listesini döndürür.
    - best: (label, prob, class_id)
    - items: [(label, prob, class_id), ...]
    """

    def __init__(self, model: BirdModel, topk: int = 5, temperature: float = 1.0):
        if topk <= 0:
            raise ValueError("topk must be >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.model = model
        self.topk = topk
        self.temperature = temperature

    def run(self, pil_img: Image.Image) -> Tuple[Tuple[str, float, int], List[Tuple[str, float, int]]]:
        """
        Görseli modele verir, (best, items) döndürür.
        - best: (etiket, olasılık, class_id)
        - items: [(etiket, olasılık, class_id), ...]
        """
        logits = self.model.predict_logits(pil_img, eval_mode=True)
        if not logits:
            raise RuntimeError("model returned empty logits")

        num_logits = len(logits)
        num_classes = len(self.model.classes)
        if num_logits != num_classes:
            raise RuntimeError(f"class count mismatch: logits={num_logits}, classes={num_classes}")

        if self.temperature != 1.0:
            logits = [x / self.temperature for x in logits]

        items = topk_from_logits(logits, self.model.classes, k=min(self.topk, num_logits))
        if not items:
            max_idx = max(range(num_logits), key=lambda i: logits[i])
            items = [(self.model.classes[max_idx], 1.0, max_idx)]

        items.sort(key=lambda t: (-float(t[1]), int(t[2])))

        best = items[0]
        best = (normalize_label(best[0]), _clip01(best[1]), best[2])
        items = [(normalize_label(lbl), _clip01(p), cid) for (lbl, p, cid) in items]

        return best, items

def _clip01(x: float) -> float:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)
