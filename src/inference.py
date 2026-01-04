import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import transforms


# ---------- Config / labels ----------
GATEKEEPER_CLASSES = ["normal", "tumor", "alzheimers"]
TUMOR_CLASSES_DEFAULT = ["Glioma", "Meningioma", "Pituitary tumor"]
ALZ_CLASSES_DEFAULT = ["ND", "VMD", "MD", "MoD"]


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: Dict[str, float]


@dataclass
class RoutingResult:
    route: str                   # "normal" | "tumor" | "alzheimers"
    route_confidence: float
    route_probs: Dict[str, float]
    final: Optional[Prediction]  # None if route == "normal"


# ---------- Helpers ----------
def _softmax_probs(logits: torch.Tensor, labels: List[str]) -> Dict[str, float]:
    probs = F.softmax(logits, dim=-1).detach().cpu().numpy().tolist()
    return {labels[i]: float(probs[i]) for i in range(len(labels))}


def _best_label(probs: Dict[str, float]) -> Tuple[str, float]:
    label = max(probs, key=probs.get)
    return label, float(probs[label])


def _default_transform(img_size: int = 300) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_checkpoint(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Invalid checkpoint format (expected dict with 'state_dict'): {path}")
    return ckpt


def build_model_from_ckpt(ckpt: dict, num_classes: int) -> torch.nn.Module:
    arch = ckpt.get("arch", "tf_efficientnet_b3")
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


class InferenceEngine:
    """
    Loads:
      - gatekeeper_model.pt  (3-class: normal/tumor/alzheimers)
      - brain_tumor_classifier.pt (3-class: glioma/meningioma/pituitary)
      - alzheimers_classifier.pt  (4-class: ND/VMD/MD/MoD)
    Runs:
      image -> gatekeeper -> route -> (tumor|alz) classifier
    """

    def __init__(
        self,
        gatekeeper_path: str,
        tumor_path: str,
        alz_path: str,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load gatekeeper
        gk_ckpt = load_checkpoint(gatekeeper_path)
        self.gk_classes = gk_ckpt.get("classes", GATEKEEPER_CLASSES)
        self.gk_img_size = (gk_ckpt.get("input_size") or [300, 300])[0]
        self.gk_model = build_model_from_ckpt(gk_ckpt, num_classes=len(self.gk_classes)).to(self.device)

        # Load tumor
        t_ckpt = load_checkpoint(tumor_path)
        self.t_classes = t_ckpt.get("classes", TUMOR_CLASSES_DEFAULT)
        self.t_img_size = (t_ckpt.get("input_size") or [300, 300])[0]
        self.t_model = build_model_from_ckpt(t_ckpt, num_classes=len(self.t_classes)).to(self.device)

        # Load alz
        a_ckpt = load_checkpoint(alz_path)
        self.a_classes = a_ckpt.get("classes", ALZ_CLASSES_DEFAULT)
        self.a_img_size = (a_ckpt.get("input_size") or [300, 300])[0]
        self.a_model = build_model_from_ckpt(a_ckpt, num_classes=len(self.a_classes)).to(self.device)

        # Transforms (can differ per model)
        self.gk_tfms = _default_transform(self.gk_img_size)
        self.t_tfms = _default_transform(self.t_img_size)
        self.a_tfms = _default_transform(self.a_img_size)

    def _prep(self, image: Image.Image, tfm: transforms.Compose) -> torch.Tensor:
        x = tfm(image.convert("RGB"))
        return x.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def route(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        x = self._prep(image, self.gk_tfms)
        logits = self.gk_model(x)
        probs = _softmax_probs(logits[0], self.gk_classes)
        label, conf = _best_label(probs)
        return label, conf, probs

    @torch.no_grad()
    def classify_tumor(self, image: Image.Image) -> Prediction:
        x = self._prep(image, self.t_tfms)
        logits = self.t_model(x)
        probs = _softmax_probs(logits[0], self.t_classes)
        label, conf = _best_label(probs)
        return Prediction(label=label, confidence=conf, probs=probs)

    @torch.no_grad()
    def classify_alzheimers(self, image: Image.Image) -> Prediction:
        x = self._prep(image, self.a_tfms)
        logits = self.a_model(x)
        probs = _softmax_probs(logits[0], self.a_classes)
        label, conf = _best_label(probs)
        return Prediction(label=label, confidence=conf, probs=probs)

    def analyze(self, image_path: str) -> RoutingResult:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")

        route, r_conf, r_probs = self.route(image)
        final = None

        if route == "tumor":
            final = self.classify_tumor(image)
        elif route == "alzheimers":
            final = self.classify_alzheimers(image)
        else:
            final = None

        return RoutingResult(
            route=route,
            route_confidence=r_conf,
            route_probs=r_probs,
            final=final,
        )
