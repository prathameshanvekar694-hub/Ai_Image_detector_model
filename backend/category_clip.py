import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# Rich zero-shot category prompt ensembles (averaged per category for stability)
CATEGORY_PROMPTS: List[Tuple[str, str, List[str]]] = [
    (
        "photo",
        "Camera / Mobile Photograph",
        [
            "a real candid photograph taken with a smartphone camera",
            "a natural outdoor or indoor real-life photograph",
            "a real photograph of a person, portrait, or family photo",
            "a printed passport photo or ID portrait photographed with a phone camera",
            "a real photo of food, animals, vehicles, streets, or everyday objects",
        ],
    ),
    (
        "screenshot",
        "Mobile / Desktop Screenshot",
        [
            "a mobile phone screenshot showing an app interface, status bar, and icons",
            "a computer desktop or web browser screenshot with menus, tabs, and UI buttons",
            "a screenshot of a chat app conversation, social media post, or phone screen",
        ],
    ),
    (
        "document",
        "Document / Text Page / ID",
        [
            "a scanned paper document, PDF page, or sheet of printed text",
            "a photograph of a printed form, receipt, invoice, book page, or letter",
            "a handwritten notebook page or exam paper",
            "an official ID card, passport page, driving license, or printed certificate",
        ],
    ),
    (
        "graphic",
        "Digital Graphic / Poster / Logo",
        [
            "a flat digital graphic design, company logo, app icon, or banner",
            "an infographic, chart, diagram, presentation slide, or poster with text",
            "an internet meme, quote card, or vector illustration",
            "a blank solid color image or simple geometric shape",
        ],
    ),
    (
        "artwork",
        "Artwork / Cartoon / Anime / 3D",
        [
            "a cartoon, anime character illustration, or comic book drawing",
            "a hand-drawn sketch, watercolor, oil painting, or traditional art",
            "a stylized 3D CGI render or digital fantasy illustration",
        ],
    ),
]

# Fine-grained human-readable scene/subtype descriptions shown in the UI badge
SUBTYPE_PROMPTS: List[Tuple[str, str]] = [
    ("Portrait / Selfie / Person", "a close-up photograph or selfie of a human face or person"),
    ("Passport / Studio ID Photo", "a formal passport-size headshot portrait photo against a plain solid background"),
    ("Group Photo / Event", "a photograph of multiple people standing together"),
    ("Mobile App / Chat Screenshot", "a smartphone screenshot showing a mobile app interface, chat, or social media feed"),
    ("Desktop / Web Browser Screenshot", "a computer screen or web browser screenshot with taskbar, tabs, or menus"),
    ("Text Page / Form / Receipt", "a printed paper document, form, letter, book page, or receipt full of text"),
    ("ID Card / Certificate", "a plastic ID card, license, passport page, or official certificate"),
    ("Logo / Icon / Flat Graphic", "a flat vector logo, icon, or minimalist graphic design"),
    ("Poster / Meme / Infographic", "a poster, banner, chart, slide, or meme containing text and graphics"),
    ("Anime / Cartoon / Drawing", "an anime, cartoon, sketch, painting, or stylized illustration"),
    ("Indoor Room / Desk / Setup", "an indoor photograph of a room, desk, computer, furniture, or kitchen"),
    ("Street / Outdoor / Nature", "an outdoor photograph of buildings, streets, vehicles, sky, or nature"),
    ("Animal / Pet / Wildlife", "a photograph of a cat, dog, bird, or animal"),
    ("Food / Drink / Meal", "a close-up photograph of food, a meal, drink, or plate"),
    ("Everyday Object / Product", "a photograph of a product, gadget, or everyday object"),
]


class ZeroShotCategoryClassifier:
    """CLIP-based semantic image category & subtype classifier with cached text embeddings."""

    def __init__(self, device: torch.device, offline_only: bool = False):
        self.device = device
        self.model: Optional[CLIPModel] = None
        self.processor: Optional[CLIPProcessor] = None
        self.source = "unavailable"
        self.cat_keys: List[str] = []
        self.cat_labels: List[str] = []
        self.cat_text_embeds: Optional[torch.Tensor] = None
        self.sub_labels: List[str] = []
        self.sub_text_embeds: Optional[torch.Tensor] = None
        self._load(offline_only=offline_only)

    def _load(self, offline_only: bool) -> None:
        try:
            proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, local_files_only=True)
            model = CLIPModel.from_pretrained(CLIP_MODEL_ID, local_files_only=True)
            self.source = "local_cache"
        except Exception:
            if offline_only:
                print(f"--> [SKIP] CLIP category model not cached ({CLIP_MODEL_ID}); offline fallback active.")
                return
            try:
                print(f"--> [DOWNLOAD] Loading CLIP category classifier ({CLIP_MODEL_ID})...")
                proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
                model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
                self.source = "huggingface_hub"
            except Exception as err:
                print(f"--> [OPTIONAL UNAVAILABLE] CLIP category model skipped ({err})")
                return

        model.to(self.device)
        model.eval()
        self.processor = proc
        self.model = model
        self._precompute_text_embeddings()
        print(f"--> [READY] CLIP Category Classifier ({CLIP_MODEL_ID}) | source={self.source}")

    @property
    def available(self) -> bool:
        return self.model is not None and self.processor is not None and self.cat_text_embeds is not None

    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        assert self.processor is not None and self.model is not None
        inp = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.inference_mode():
            feats = self.model.get_text_features(**inp)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feats

    def _precompute_text_embeddings(self) -> None:
        cat_embs = []
        for key, label, prompts in CATEGORY_PROMPTS:
            emb = self._encode_texts(prompts).mean(dim=0)
            emb = emb / emb.norm().clamp(min=1e-6)
            self.cat_keys.append(key)
            self.cat_labels.append(label)
            cat_embs.append(emb)
        self.cat_text_embeds = torch.stack(cat_embs, dim=0)

        self.sub_labels = [lbl for lbl, _ in SUBTYPE_PROMPTS]
        self.sub_text_embeds = self._encode_texts([p for _, p in SUBTYPE_PROMPTS])

    def classify(self, image: Image.Image) -> Dict[str, Any]:
        if not self.available:
            return {"available": False, "category": None, "category_label": None, "subtype": None, "scores": {}, "confidence": 0.0}

        assert self.processor is not None and self.model is not None
        assert self.cat_text_embeds is not None and self.sub_text_embeds is not None

        rgb = image.convert("RGB")
        inp = self.processor(images=[rgb], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            img_feats = self.model.get_image_features(**inp)
            if not isinstance(img_feats, torch.Tensor):
                img_feats = img_feats.pooler_output if hasattr(img_feats, "pooler_output") else img_feats[0]
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)

            logit_scale = self.model.logit_scale.exp().clamp(max=100.0)
            cat_logits = (img_feats @ self.cat_text_embeds.T) * logit_scale
            cat_probs = torch.softmax(cat_logits, dim=-1)[0].detach().cpu().numpy()

            sub_logits = (img_feats @ self.sub_text_embeds.T) * logit_scale
            sub_probs = torch.softmax(sub_logits, dim=-1)[0].detach().cpu().numpy()

        best_i = int(np.argmax(cat_probs))
        best_sub_i = int(np.argmax(sub_probs))
        scores = {k: round(float(p), 4) for k, p in zip(self.cat_keys, cat_probs)}
        return {
            "available": True,
            "category": self.cat_keys[best_i],
            "category_label": self.cat_labels[best_i],
            "confidence": round(float(cat_probs[best_i]), 4),
            "subtype": self.sub_labels[best_sub_i],
            "subtype_confidence": round(float(sub_probs[best_sub_i]), 4),
            "scores": scores,
        }
