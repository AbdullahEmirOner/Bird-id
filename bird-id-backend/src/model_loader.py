# src/model_loader.py
from __future__ import annotations
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .config import settings


def _load_classes(path: str) -> List[str]:
    """
    CUB_200_2011/classes.txt formatını destekler:
      1 Black_footed_Albatross
      2 Laysan_Albatross
      ...
    Eğer satırda indeks yoksa (sadece isim), düz okur.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"classes file not found: {path}")
    classes: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # "1 Black_footed_Albatross" → ["1","Black_footed_Albatross"]
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                classes.append(parts[1])
            else:
                classes.append(line)
    return classes


def _build_preprocess(img_size: int = 224) -> transforms.Compose:
    """
    Eğitimde ImageNet istatistikleriyle normalize edildiğini varsayan
    klasik ResNet ön-işleme. (Eğitim farklıysa burayı senkronize et.)
    """
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet
            std=[0.229, 0.224, 0.225],
        ),
    ])


def _maybe_strip_prefix(state_dict: dict, prefix: str = "module.") -> dict:
    """
    DDP/DP ile eğitilmiş modellerde anahtarlar 'module.' ile başlayabilir.
    """
    if not any(k.startswith(prefix) for k in state_dict.keys()):
        return state_dict
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()}


class BirdModel:
    """
    - Model checkpoint'ini yükler
    - Sınıf etiketlerini tutar
    - PIL.Image girdisinden logits (float list) üretir
    """

    def __init__(
        self,
        ckpt_path: str,
        classes_file: str,
        device: str = "cpu",
        img_size: int = 224,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.classes: List[str] = _load_classes(classes_file)
        self.img_size = img_size
        self.preprocess = _build_preprocess(img_size)
        self.model = self._load_model(ckpt_path, num_classes=len(self.classes)).to(self.device)
        self.model.eval()  # güvenlik için eval modunda

        # İsteğe bağlı: ilk çağrıda cold-start gecikmesini azaltmak için kısa warmup
        self._warmup()

    # ----- public API -----
    @torch.inference_mode()
    def predict_logits(self, pil_img: Image.Image, eval_mode: bool = True) -> List[float]:
        """
        PIL image → logits (float list). Softmax UYGULAMAZ.
        Predictör softmax/top-k hesaplar.
        """
        if eval_mode:
            self.model.eval()

        if pil_img.mode not in ("RGB", "RGBA"):
            pil_img = pil_img.convert("RGB")

        x = self.preprocess(pil_img)  # C,H,W (float tensor)
        x = x.unsqueeze(0).to(self.device, non_blocking=True)  # 1,C,H,W

        out: torch.Tensor = self.model(x)  # [1, num_classes]
        if out.ndim == 2 and out.size(0) == 1:
            out = out[0]
        return out.detach().float().cpu().tolist()

    # ----- internal helpers -----
    def _load_model(self, ckpt_path: str, num_classes: int) -> nn.Module:
        """
        Checkpoint'i yükler. ResNet50 başlığı (fc) num_classes'e göre ayarlanır.
        Eğitimi farklı bir mimari ile yaptıysan burayı güncelle.
        """
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"model checkpoint not found: {ckpt_path}")

        # Varsayılan: torchvision resnet50
        from torchvision.models import resnet50, ResNet50_Weights
        backbone = resnet50(weights=None)  # eğitimde zaten kendi ağırlıkların var
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)

        ckpt = torch.load(ckpt_path, map_location="cpu")
        # Bazı checkpoint'ler {"model_state_dict":..., "epoch":...} gibi olabilir
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        else:
            state = ckpt

        state = _maybe_strip_prefix(state, "module.")
        # Bazı eğitim scriptleri başlığı "fc.weight" yerine "classifier.*" olarak kaydedebilir.
        # Uymuyorsa strict=False ile yükleyelim.
        missing, unexpected = backbone.load_state_dict(state, strict=False)
        if missing:
            print(f"[model_loader] missing keys: {missing[:6]}{'...' if len(missing)>6 else ''}")
        if unexpected:
            print(f"[model_loader] unexpected keys: {unexpected[:6]}{'...' if len(unexpected)>6 else ''}")

        return backbone

    @torch.inference_mode()
    def _warmup(self) -> None:
        """
        Küçük bir dummy forward ile kernel/graph cache ısındır.
        """
        import torch
        x = torch.zeros(1, 3, self.img_size, self.img_size, dtype=torch.float32, device=self.device)
        _ = self.model(x)


# Kolay kurulum için küçük bir yardımcı
def load_default_model() -> BirdModel:
    return BirdModel(
        ckpt_path=settings.model_ckpt,
        classes_file=settings.classes_file,
        device=settings.device,
        img_size=224,
    )
