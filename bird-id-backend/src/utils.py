# src/utils.py
from __future__ import annotations
from typing import List, Tuple
import math, re


# --- softmax ve top-k hesaplama ---------------------------------------------
def _softmax(xs: List[float]) -> List[float]:
    # NaN/inf koruması + sayısal stabilite
    clean = [
        x
        for x in xs
        if isinstance(x, (int, float))
        and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))
    ]
    m = max(clean) if clean else 0.0
    exps = []
    for x in xs:
        if x is None or (
            isinstance(x, float) and (math.isnan(x) or math.isinf(x))
        ):
            exps.append(0.0)
        else:
            exps.append(math.exp(float(x) - float(m)))
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def topk_from_logits(
    logits: List[float], classes: List[str], k: int = 5
) -> List[Tuple[str, float, int]]:
    """
    logits(list[float]) -> [(label, prob, class_id=int index)]  length = min(k, n_classes)
    """
    if not logits or len(logits) != len(classes):
        raise ValueError(
            f"logits/classes length mismatch: {len(logits)} vs {len(classes)}"
        )
    probs = _softmax(logits)
    n = len(probs)
    k = max(1, min(k, n))
    # en büyük k indeks
    idxs = sorted(range(n), key=lambda i: probs[i], reverse=True)[:k]
    # deterministik: prob desc, id asc
    idxs.sort(key=lambda i: (-probs[i], i))
    return [(classes[i], float(probs[i]), int(i)) for i in idxs]


# --- label normalization -----------------------------------------------------
def normalize_label(label: str) -> str:
    """
    '003.Sooty_Albatross' -> 'Sooty Albatross'
    '1 Black_footed_Albatross' -> 'Black footed Albatross'
    'Black/footed-Albatross' -> 'Black footed Albatross'
    """
    if not isinstance(label, str):
        return str(label)
    s = label.strip()
    # baştaki sayısal prefix ve ayraçları temizle
    s = re.sub(r"^\s*\d+\s*[\.\-_]?\s*", "", s)
    # alt çizgi / tire / slash -> boşluk
    s = s.replace("_", " ").replace("-", " ").replace("/", " ")
    # çoklu boşluk -> tek boşluk
    s = re.sub(r"\s+", " ", s).strip()
    # ilk harfi büyüt
    return s[:1].upper() + s[1:]
