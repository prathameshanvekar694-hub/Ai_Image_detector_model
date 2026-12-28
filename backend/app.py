from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification

from category_clip import ZeroShotCategoryClassifier
from forensics import (
    compute_fft_spectral_metrics,
    compute_splicing_analysis,
    detect_document_image,
    detect_faces_in_image,
    detect_non_photo_graphic,
    detect_screenshot,
    detect_visible_ai_watermarks,
    extract_metadata,
)


app = FastAPI(title="Detector AI — Photo, Deepfake, AI-Edit, Screenshot & Category Forensics")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    p = request.url.path.lower()
    if p == "/" or p.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")
SERVER_PORT = int(os.environ.get("PORT", 5001))
OFFLINE_ONLY = os.environ.get("AVISHAKAR_OFFLINE", "0") == "1"

ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}

# Strictly role-separated Multi-Model Ensemble (benchmarked on D:\avishakar\datasets\val 50 AI + 50 Real):
# - wiltodelta ONNX v11 (0.60): 96-97% standalone, 0/50 FP, 24x24 patch heatmap + 10-provider attribution
# - SigLIP2 (0.30): strong generalist semantic AI detector
# - SDXL Swin (0.10): weak legacy tie-breaker (demoted from 0.40 after 79% acc / 17/50 FP benchmark)
# - Deepfake Specialist ViT: runs ONLY on detected face crops (corroborated with SigLIP2 + wiltodelta ONNX)
# - Semantic Category Classifier (CLIP): identifies Photo vs Screenshot vs Document vs Graphic vs Artwork
RAIW_WEIGHT = 0.60

ENSEMBLE_SPECS = [
    {
        "key": "siglip2",
        "label": "SigLIP2 AI Detector",
        "model_id": "Ateeqq/ai-vs-human-image-detector",
        "role": "general",
        "weight": 0.30,
        "temp": 1.30,
        "required": True,
    },
    {
        "key": "sdxl_swin",
        "label": "SDXL/Modern Swin Detector",
        "model_id": "Organika/sdxl-detector",
        "role": "general",
        "weight": 0.10,
        "temp": 1.25,
        "required": False,
    },
    {
        "key": "deepfake_vit",
        "label": "Deepfake / Face-Swap ViT v2",
        "model_id": "prithivMLmods/Deep-Fake-Detector-v2-Model",
        "role": "deepfake",
        "weight": 0.72,
        "temp": 1.45,
        # Verified empirically on Hemg (99 held-out faces) + Val real photos: HF id2label is INVERTED!
        # ai_idx=1 gave 7.07% acc (95.9% Real FPR); ai_idx=0 gives 92.93% acc (4.1% Real FPR).
        "ai_idx_override": 0,
        "required": False,
    },
    {
        "key": "deepfake_exp",
        "label": "Deepfake ViT Exp-02-21",
        "model_id": "prithivMLmods/Deepfake-Detection-Exp-02-21",
        "role": "deepfake",
        "weight": 0.28,
        "temp": 1.35,
        "required": False,
    },
]

AI_LABEL_TOKENS = ("ai", "fake", "deepfake", "artificial", "synthetic", "generated", "spoof")
REAL_LABEL_TOKENS = ("real", "hum", "human", "realism", "authentic", "natural", "bona")


def resolve_ai_index(model) -> int:
    """Dynamically determine the AI/Fake class index from model.config.id2label."""
    id2label = getattr(model.config, "id2label", None) or {}
    for idx_raw, lbl_raw in id2label.items():
        lbl = str(lbl_raw).lower()
        if any(tok in lbl for tok in AI_LABEL_TOKENS):
            return int(idx_raw)
    if len(id2label) == 2:
        for idx_raw, lbl_raw in id2label.items():
            lbl = str(lbl_raw).lower()
            if any(tok in lbl for tok in REAL_LABEL_TOKENS):
                return 1 - int(idx_raw)
    return 0


def load_single_model(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    model_id = spec["model_id"]
    proc = None
    model = None
    try:
        proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(model_id, local_files_only=True)
        source = "local_cache"
    except Exception as local_err:
        if OFFLINE_ONLY:
            print(f"--> [SKIP] {spec['key']} not in local cache ({model_id}); AVISHAKAR_OFFLINE=1.")
            return None
        try:
            print(f"--> [DOWNLOAD] Loading {spec['label']} ({model_id})...")
            proc = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForImageClassification.from_pretrained(model_id)
            source = "huggingface_hub"
        except Exception as net_err:
            if spec.get("required"):
                raise RuntimeError(f"Failed to load required model {model_id}: {net_err}") from local_err
            print(f"--> [OPTIONAL UNAVAILABLE] {spec['key']} skipped ({net_err})")
            return None

    model.to(device)
    model.eval()
    if "ai_idx_override" in spec and spec["ai_idx_override"] is not None:
        ai_idx = int(spec["ai_idx_override"])
        override_note = " [OVERRIDE: inverted HF id2label corrected]"
    else:
        ai_idx = resolve_ai_index(model)
        override_note = ""
    print(
        f"--> [READY] {spec['label']} ({model_id}) | role={spec['role']} | source={source} | "
        f"ai_idx={ai_idx}{override_note} | id2label={getattr(model.config, 'id2label', {})}"
    )
    return {
        **spec,
        "proc": proc,
        "model": model,
        "ai_idx": ai_idx,
        "id2label": dict(getattr(model.config, "id2label", {})),
        "source": source,
    }


def load_ensemble() -> List[Dict[str, Any]]:
    loaded: List[Dict[str, Any]] = []
    for spec in ENSEMBLE_SPECS:
        entry = load_single_model(spec)
        if entry is not None:
            loaded.append(entry)
    print(f"--> Forensic ensemble active with {len(loaded)} model(s) on {device}.")
    return loaded


def load_raiw_detector() -> Optional[Dict[str, Any]]:
    """Load CPU-only wiltodelta/ai-image-detector (remove-ai-watermarks ONNX v11) with safe fallback."""
    try:
        import remove_ai_watermarks as raiw

        classify_fn = raiw.classify_source
        # Warm-check local cache availability without stalling in offline mode
        if OFFLINE_ONLY:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        print("--> [READY] wiltodelta ONNX v11 (remove-ai-watermarks) | role=general_onnx+heatmap+attribution | weight=0.60")
        return {
            "key": "raiw_v11",
            "label": "wiltodelta ONNX v11",
            "model_id": "wiltodelta/raiw-source-classify",
            "role": "general_onnx",
            "weight": RAIW_WEIGHT,
            "classify_fn": classify_fn,
            "source": "onnx_cpu",
        }
    except Exception as exc:
        print(f"--> [OPTIONAL UNAVAILABLE] wiltodelta ONNX v11 skipped ({exc})")
        return None


FUSION_META_PATH = os.path.join(BASE_DIR, "fusion_meta.pt")
RAIW_PROVIDERS = (
    "openai",
    "google",
    "bytedance",
    "flux",
    "stable_diffusion",
    "meta",
    "midjourney",
    "ideogram",
    "firefly",
    "xai",
)


class _FusionLogistic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class _FusionMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _safe_logit(p: float) -> float:
    pc = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return math.log(pc / (1.0 - pc))


def load_fusion_meta() -> Optional[Dict[str, Any]]:
    """Load trained 1500-image calibrated TinyMLP fusion meta-classifier (98.33-98.67% held-out test)."""
    if not os.path.isfile(FUSION_META_PATH):
        return None
    try:
        ckpt = torch.load(FUSION_META_PATH, map_location="cpu", weights_only=False)
        in_dim = int(ckpt["in_dim"])
        kind = str(ckpt.get("kind", "mlp"))
        mdl = _FusionMLP(in_dim) if kind == "mlp" else _FusionLogistic(in_dim)
        mdl.load_state_dict(ckpt["state_dict"])
        mdl.eval()
        mu = ckpt["feat_mean"].numpy().astype(np.float32)
        sd = np.maximum(ckpt["feat_std"].numpy().astype(np.float32), 1e-4)
        print(
            f"--> [READY] Calibrated Fusion Meta-Classifier ({ckpt.get('tag', kind)}) | "
            f"test_acc={ckpt.get('test_metrics', {}).get('acc')}% | train={ckpt.get('train_size')} test={ckpt.get('test_size')}"
        )
        return {
            "model": mdl,
            "mu": mu,
            "sd": sd,
            "kind": kind,
            "tag": str(ckpt.get("tag", kind)),
            "in_dim": in_dim,
            "test_metrics": ckpt.get("test_metrics") or {},
            "train_size": int(ckpt.get("train_size", 0)),
            "test_size": int(ckpt.get("test_size", 0)),
        }
    except Exception as exc:
        print(f"--> [WARN] Could not load fusion_meta.pt ({exc}); falling back to fixed ensemble weights.")
        return None


FACE_META_PATH = os.path.join(BASE_DIR, "face_meta.pt")


def load_face_meta() -> Optional[Dict[str, Any]]:
    """Load trained Hemg face-swap/deepfake calibrated MLP (95.96% held-out, ViT-v2 polarity fixed)."""
    if not os.path.isfile(FACE_META_PATH):
        return None
    try:
        ckpt = torch.load(FACE_META_PATH, map_location="cpu", weights_only=False)
        in_dim = int(ckpt["in_dim"])
        kind = str(ckpt.get("kind", "mlp"))
        mdl = _FusionMLP(in_dim) if kind == "mlp" else _FusionLogistic(in_dim)
        mdl.load_state_dict(ckpt["state_dict"])
        mdl.eval()
        mu = ckpt["feat_mean"].numpy().astype(np.float32)
        sd = np.maximum(ckpt["feat_std"].numpy().astype(np.float32), 1e-4)
        print(
            f"--> [READY] Calibrated Face-Swap Classifier ({ckpt.get('tag', kind)}) | "
            f"test_acc={ckpt.get('test_metrics', {}).get('acc')}% | train={ckpt.get('train_size')} test={ckpt.get('test_size')}"
        )
        return {
            "model": mdl,
            "mu": mu,
            "sd": sd,
            "kind": kind,
            "tag": str(ckpt.get("tag", kind)),
            "in_dim": in_dim,
            "test_metrics": ckpt.get("test_metrics") or {},
            "train_size": int(ckpt.get("train_size", 0)),
            "test_size": int(ckpt.get("test_size", 0)),
        }
    except Exception as exc:
        print(f"--> [WARN] Could not load face_meta.pt ({exc}); falling back to weighted dual-ViT.")
        return None


ENSEMBLE = load_ensemble()
RAIW_DETECTOR = load_raiw_detector()
FUSION_META = load_fusion_meta()
FACE_META = None
CATEGORY_MODEL = ZeroShotCategoryClassifier(device=device, offline_only=OFFLINE_ONLY)


def score_images_with_model(entry: Dict[str, Any], images: List[Image.Image]) -> List[float]:
    """Run batched inference for one model and return calibrated AI/fake probabilities."""
    if not images:
        return []
    proc = entry["proc"]
    model = entry["model"]
    ai_idx = int(entry["ai_idx"])
    temp = float(entry.get("temp", 1.25))

    inputs = proc(images=images, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits / temp, dim=-1)[:, ai_idx].detach().cpu().numpy()
    return [float(np.clip(p, 0.0, 1.0)) for p in probs]


def generate_overlapping_crops(image: Image.Image) -> List[Tuple[int, int, int, int]]:
    """Generate balanced overlapping spatial zones for localized AI-edit/added-person detection."""
    w, h = image.size
    boxes: List[Tuple[int, int, int, int]] = []
    if w < 220 or h < 220:
        return boxes

    aspect = w / float(h)
    if aspect >= 1.25:
        cols, rows = 3, 2
        cw, ch = int(w * 0.44), int(h * 0.68)
    elif aspect <= 0.8:
        cols, rows = 2, 3
        cw, ch = int(w * 0.68), int(h * 0.44)
    else:
        cols, rows = 2, 2
        cw, ch = int(w * 0.58), int(h * 0.58)

    xs = [int(round(i * (w - cw) / max(1, cols - 1))) for i in range(cols)]
    ys = [int(round(j * (h - ch) / max(1, rows - 1))) for j in range(rows)]
    for y0 in ys:
        for x0 in xs:
            boxes.append((x0, y0, min(w, x0 + cw), min(h, y0 + ch)))

    if 0.65 <= aspect <= 1.65:
        fw, fh = int(w * 0.48), int(h * 0.54)
        fx0 = (w - fw) // 2
        fy0 = max(0, int(h * 0.08))
        boxes.append((fx0, fy0, min(w, fx0 + fw), min(h, fy0 + fh)))

    return boxes


def expand_face_box(box: Tuple[int, int, int, int], w: int, h: int, pad_frac: float = 0.22) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    px, py = int(bw * pad_frac), int(bh * pad_frac)
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def validate_and_read_static_image(file: UploadFile, contents: bytes) -> Image.Image:
    """Strictly allow static JPG, PNG, and WEBP images; reject videos & animated files."""
    fname = (file.filename or "").lower()
    ext = os.path.splitext(fname)[1]
    ctype = (file.content_type or "").lower().split(";")[0].strip()

    if ctype.startswith("video/") or ext in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv", ".flv", ".3gp"}:
        raise HTTPException(status_code=400, detail="Only static images (JPG, PNG, WEBP) are supported.")
    if ctype == "image/gif" or ext == ".gif":
        raise HTTPException(status_code=400, detail="Animated GIF files are not supported.")
    if ctype and ctype not in ALLOWED_MIME_TYPES and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload a static JPG, PNG, or WEBP image.")
    if not contents or len(contents) < 32:
        raise HTTPException(status_code=400, detail="Empty or corrupted image file.")

    try:
        raw_image = Image.open(io.BytesIO(contents))
        fmt = (raw_image.format or "").upper()
        if fmt not in ALLOWED_PIL_FORMATS:
            raise HTTPException(status_code=400, detail="Only static JPG, PNG, and WEBP image files are supported.")
        if getattr(raw_image, "is_animated", False) or int(getattr(raw_image, "n_frames", 1)) > 1:
            raise HTTPException(status_code=400, detail="Animated images are not supported.")
        raw_image.load()
        return raw_image
    except HTTPException:
        raise
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image file. Upload a valid static JPG, PNG, or WEBP image.")


def run_ensemble_detection(
    image: Image.Image,
    fft_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Role-separated multi-model scan:
    1) Generalist models (SigLIP2 + Swin) score full-frame + overlapping spatial zones.
    2) Deepfake specialist (ViT) scores ONLY real OpenCV-detected face crops at dual pads
       and cross-checks against SigLIP2 on each tight face crop.
    """
    gh, gw = 16, 16
    full_view = image.convert("RGB")
    w, h = full_view.size

    crop_rects = generate_overlapping_crops(full_view)
    crop_imgs = [full_view.crop(rect) for rect in crop_rects]

    face_boxes, face_detector_type = detect_faces_in_image(full_view)
    tight_face_imgs = [full_view.crop(expand_face_box(b, w, h, pad_frac=0.18)) for b in face_boxes]
    seam_face_imgs = [full_view.crop(expand_face_box(b, w, h, pad_frac=0.40)) for b in face_boxes]

    general_models = [e for e in ENSEMBLE if e["role"] == "general"]
    deepfake_models = [e for e in ENSEMBLE if e["role"] == "deepfake"]

    model_scores: Dict[str, float] = {}
    general_full_probs: List[float] = []
    full_weighted_sum = 0.0
    full_weight_total = 0.0
    general_crop_grids: List[Tuple[float, List[float]]] = []

    # Overlap wiltodelta ONNX (C++ runtime, GIL-free) with PyTorch vision models for ~2x faster CPU response!
    raiw_future = None
    _bg_pool = None
    if RAIW_DETECTOR is not None:
        _bg_pool = ThreadPoolExecutor(max_workers=1)
        raiw_future = _bg_pool.submit(RAIW_DETECTOR["classify_fn"], full_view, return_heatmap=True)

    for entry in general_models:
        weight = float(entry["weight"])
        # Speed optimization (0.00% accuracy loss): run overlapping crops ONLY on SigLIP2 when wiltodelta/fusion_meta
        # are active; SDXL Swin only contributes full-frame tie-breaker & fusion_meta scalar (1.43s -> 0.22s!).
        use_crops = (entry["key"] == "siglip2") or (RAIW_DETECTOR is None)
        batch = [full_view] + crop_imgs if use_crops else [full_view]
        probs = score_images_with_model(entry, batch)
        full_p = probs[0]
        crop_ps = probs[1:]
        model_scores[entry["label"]] = round(full_p * 100.0, 1)
        general_full_probs.append(full_p)
        full_weighted_sum += weight * full_p
        full_weight_total += weight
        if crop_ps:
            general_crop_grids.append((weight, crop_ps))

    # Collect parallel wiltodelta ONNX v11 result (24x24 patch heatmap + 10-provider attribution!)
    raiw_active = False
    raiw_full_prob: Optional[float] = None
    raiw_provider = "unknown"
    raiw_subfamily = None
    raiw_fine_subfamily = None
    raiw_confidence = 0.0
    raiw_revision = ""
    raiw_patch_heatmap = None
    raiw_suspicious_regions: List[Dict[str, Any]] = []
    face_raiw_scores: Optional[List[float]] = None

    raiw_pooled_scores: Dict[str, float] = {}
    if raiw_future is not None and RAIW_DETECTOR is not None:
        try:
            raiw_res = raiw_future.result()
            raiw_full_prob = float(np.clip(raiw_res.synthetic_probability, 0.0, 1.0))
            raiw_active = True
            raiw_provider = str(raiw_res.label or "unknown")
            raiw_subfamily = raiw_res.version_subfamily
            raiw_fine_subfamily = raiw_res.fine_subfamily
            raiw_confidence = float(np.clip(raiw_res.confidence or 0.0, 0.0, 1.0))
            raiw_revision = str(raiw_res.model_revision or "")
            raiw_pooled_scores = dict(raiw_res.pooled_scores or {})
            if raiw_res.patch_heatmap is not None:
                raiw_patch_heatmap = np.asarray(raiw_res.patch_heatmap, dtype=np.float32)
            raiw_suspicious_regions = list(raiw_res.suspicious_regions or [])
            w_raiw = float(RAIW_DETECTOR["weight"])
            model_scores[RAIW_DETECTOR["label"]] = round(raiw_full_prob * 100.0, 1)
            full_weighted_sum += w_raiw * raiw_full_prob
            full_weight_total += w_raiw
        except Exception as raiw_err:
            print(f"--> [WARN] wiltodelta ONNX full-frame inference skipped: {raiw_err}")
        finally:
            if _bg_pool is not None:
                _bg_pool.shutdown(wait=False)

    deepfake_full_prob: Optional[float] = None
    face_deepfake_scores: List[float] = []
    face_general_scores: List[float] = []
    face_meta_scores: Optional[List[float]] = None
    active_df_models = deepfake_models if deepfake_models else (general_models[:1] if general_models else [])
    gen_face_entry = general_models[0] if general_models else None

    if face_boxes and active_df_models:
        all_face_imgs = tight_face_imgs + seam_face_imgs
        n_faces = len(face_boxes)

        # Overlap CPU ONNX face cross-checks (GIL-free, with patch stats for face_meta.pt!) with PyTorch dual-ViT!
        face_raiw_future = None
        _f_pool = None
        if raiw_active and RAIW_DETECTOR is not None:
            def _score_faces_raiw():
                out_p: List[float] = []
                out_hm: List[Tuple[float, float, float]] = []
                for fimg in tight_face_imgs:
                    try:
                        fr = RAIW_DETECTOR["classify_fn"](fimg, return_heatmap=True)
                        rp = float(np.clip(fr.synthetic_probability, 0.0, 1.0))
                        if fr.patch_heatmap is not None:
                            fhm = np.clip(np.asarray(fr.patch_heatmap, dtype=np.float32), 0.0, 1.0)
                            out_hm.append((float(np.median(fhm)), float(np.percentile(fhm, 90)), float(fhm.max())))
                        else:
                            out_hm.append((rp, rp, rp))
                        out_p.append(rp)
                    except Exception:
                        fb = raiw_full_prob if raiw_full_prob is not None else 0.0
                        out_p.append(fb)
                        out_hm.append((fb, fb, fb))
                return out_p, out_hm

            _f_pool = ThreadPoolExecutor(max_workers=1)
            face_raiw_future = _f_pool.submit(_score_faces_raiw)

        df_w_sum = np.zeros(n_faces, dtype=np.float32)
        df_w_tot = 0.0
        per_key_tight: Dict[str, List[float]] = {}
        for df_e in active_df_models:
            wt = float(df_e.get("weight", 1.0))
            raw_fp = score_images_with_model(df_e, all_face_imgs)
            tight_ps = raw_fp[:n_faces]
            seam_ps = raw_fp[n_faces:]
            per_key_tight[df_e["key"]] = tight_ps
            blended_ps = [float(np.clip(0.60 * tp + 0.40 * sp, 0.0, 1.0)) for tp, sp in zip(tight_ps, seam_ps)]
            df_w_sum += wt * np.asarray(blended_ps, dtype=np.float32)
            df_w_tot += wt
            if deepfake_models:
                model_scores[df_e["label"] + " (Peak Face)"] = round(max(blended_ps) * 100.0, 1)

        face_deepfake_scores = [float(np.clip(x / max(df_w_tot, 1e-6), 0.0, 1.0)) for x in df_w_sum]

        if gen_face_entry is not None:
            face_general_scores = score_images_with_model(gen_face_entry, tight_face_imgs)
        else:
            face_general_scores = [0.0] * n_faces

        face_raiw_hm_stats: Optional[List[Tuple[float, float, float]]] = None
        if face_raiw_future is not None:
            try:
                face_raiw_scores, face_raiw_hm_stats = face_raiw_future.result()
            except Exception:
                face_raiw_scores = None
                face_raiw_hm_stats = None
            finally:
                if _f_pool is not None:
                    _f_pool.shutdown(wait=False)

        # Score each tight face crop with trained Hemg face_meta.pt (95.96% held-out, ViT-v2 polarity fixed!)
        if (
            FACE_META is not None
            and "deepfake_vit" in per_key_tight
            and "deepfake_exp" in per_key_tight
            and face_raiw_scores is not None
            and face_raiw_hm_stats is not None
        ):
            try:
                fm_list: List[float] = []
                for fi in range(n_faces):
                    v2p = float(per_key_tight["deepfake_vit"][fi])
                    exp_p = float(per_key_tight["deepfake_exp"][fi])
                    sgp = float(face_general_scores[fi])
                    rp = float(face_raiw_scores[fi])
                    hm_med, hm_p90, hm_max = face_raiw_hm_stats[fi]
                    fv = np.asarray(
                        [v2p, _safe_logit(v2p), exp_p, _safe_logit(exp_p), sgp, _safe_logit(sgp), rp, _safe_logit(rp), hm_med, hm_p90, hm_max],
                        dtype=np.float32,
                    )
                    if fv.shape[0] == FACE_META["in_dim"]:
                        fxn = (fv - FACE_META["mu"]) / FACE_META["sd"]
                        with torch.inference_mode():
                            fm_list.append(float(torch.sigmoid(FACE_META["model"](torch.tensor(fxn, dtype=torch.float32).unsqueeze(0))).item()))
                if len(fm_list) == n_faces:
                    face_meta_scores = fm_list
                    model_scores["Calibrated Face-Swap MLP (Hemg)"] = round(max(fm_list) * 100.0, 1)
            except Exception as fme:
                print(f"--> [WARN] face_meta inference skipped: {fme}")
    elif face_detector_type in ("unavailable", "missing_cascades") and deepfake_models:
        df_full = score_images_with_model(deepfake_models[0], [full_view])[0]
        deepfake_full_prob = df_full
        model_scores[deepfake_models[0]["label"] + " (Full-Frame Fallback)"] = round(df_full * 100.0, 1)

    base_ensemble_ai = full_weighted_sum / max(full_weight_total, 1e-6)
    if raiw_active and raiw_full_prob is not None and general_full_probs:
        disagreement = float(abs(raiw_full_prob - general_full_probs[0]))
    else:
        disagreement = (
            float(max(general_full_probs) - min(general_full_probs))
            if len(general_full_probs) >= 2
            else 0.0
        )

    combined_crop_scores: List[float] = []
    if crop_rects and general_crop_grids:
        total_w = sum(wt for wt, _ in general_crop_grids) or 1.0
        for ci in range(len(crop_rects)):
            val = sum(wt * cps[ci] for wt, cps in general_crop_grids if ci < len(cps)) / total_w
            combined_crop_scores.append(float(val))

    # Trained 1500-image TinyMLP fusion meta-classifier (98.33-98.67% held-out test, BCE 0.0668!)
    fusion_meta_used = False
    fusion_meta_prob: Optional[float] = None
    if FUSION_META is not None and raiw_active and raiw_full_prob is not None and len(general_full_probs) >= 2 and fft_metrics is not None:
        try:
            pscores = [float(np.clip(raiw_pooled_scores.get(pv, 0.0), -10.0, 10.0)) for pv in RAIW_PROVIDERS]
            if raiw_patch_heatmap is not None:
                hm_f = np.clip(np.asarray(raiw_patch_heatmap, dtype=np.float32), 0.0, 1.0)
                hm_stats = [
                    float(hm_f.min()),
                    float(np.median(hm_f)),
                    float(np.percentile(hm_f, 75)),
                    float(np.percentile(hm_f, 90)),
                    float(np.percentile(hm_f, 95)),
                    float(hm_f.max()),
                    float(np.mean(hm_f >= 0.62)),
                    float(np.mean(hm_f <= 0.25)),
                ]
            else:
                hm_stats = [raiw_full_prob] * 6 + [1.0 if raiw_full_prob >= 0.62 else 0.0, 1.0 if raiw_full_prob <= 0.25 else 0.0]
            sig_p_f = float(general_full_probs[0])
            swin_p_f = float(general_full_probs[1])
            feat_vec = np.asarray(
                [raiw_full_prob, _safe_logit(raiw_full_prob)]
                + pscores
                + hm_stats
                + [sig_p_f, _safe_logit(sig_p_f), swin_p_f, _safe_logit(swin_p_f)]
                + [
                    float(fft_metrics["high_freq_share"]),
                    float(fft_metrics["mid_freq_share"]),
                    float(fft_metrics["spectral_spike_score"]),
                ],
                dtype=np.float32,
            )
            if feat_vec.shape[0] == FUSION_META["in_dim"]:
                xn = (feat_vec - FUSION_META["mu"]) / FUSION_META["sd"]
                with torch.inference_mode():
                    fusion_meta_prob = float(
                        torch.sigmoid(FUSION_META["model"](torch.tensor(xn, dtype=torch.float32).unsqueeze(0))).item()
                    )
                fusion_meta_used = True
                model_scores["Calibrated Fusion MLP (1500-img)"] = round(fusion_meta_prob * 100.0, 1)
        except Exception as fm_err:
            print(f"--> [WARN] fusion_meta inference skipped: {fm_err}")

    if combined_crop_scores:
        crop_med = float(np.median(combined_crop_scores))
        real_crops = sum(1 for s in combined_crop_scores if s <= 0.30)
        ai_crops = sum(1 for s in combined_crop_scores if s >= 0.68)
        if fusion_meta_used and fusion_meta_prob is not None:
            # Trust the 1500-image calibrated meta-classifier directly (already incorporates 24x24 patch stats!)
            ai_prob = fusion_meta_prob
        elif raiw_active:
            # Keep wiltodelta's calibrated 0/50 FP full-frame anchor strong while honoring real-crop consensus
            if ai_crops == 0 and real_crops >= len(combined_crop_scores) - 1 and crop_med < 0.25:
                ai_prob = 0.72 * base_ensemble_ai + 0.28 * crop_med
            else:
                ai_prob = 0.88 * base_ensemble_ai + 0.12 * crop_med
        else:
            if ai_crops == 0 and real_crops >= len(combined_crop_scores) - 1 and crop_med < 0.25:
                ai_prob = 0.42 * base_ensemble_ai + 0.58 * crop_med
            elif ai_crops >= 1 and real_crops >= 2:
                ai_prob = 0.55 * base_ensemble_ai + 0.45 * crop_med
            else:
                ai_prob = 0.74 * base_ensemble_ai + 0.26 * crop_med
    else:
        ai_prob = fusion_meta_prob if (fusion_meta_used and fusion_meta_prob is not None) else base_ensemble_ai

    grid_sum = np.full((gh, gw), base_ensemble_ai * 0.25, dtype=np.float32)
    grid_cnt = np.full((gh, gw), 0.25, dtype=np.float32)
    region_boxes: List[Tuple[int, int, int, int, float]] = []

    for rect, score in zip(crop_rects, combined_crop_scores):
        x0, y0, x1, y1 = rect
        region_boxes.append((x0, y0, x1, y1, score))
        gx0 = max(0, min(gw - 1, int(round(x0 * gw / max(1, w)))))
        gx1 = max(gx0 + 1, min(gw, int(round(x1 * gw / max(1, w)))))
        gy0 = max(0, min(gh - 1, int(round(y0 * gh / max(1, h)))))
        gy1 = max(gy0 + 1, min(gh, int(round(y1 * gh / max(1, h)))))
        grid_sum[gy0:gy1, gx0:gx1] += score
        grid_cnt[gy0:gy1, gx0:gx1] += 1.0

    region_ai_grid = np.clip(grid_sum / np.maximum(grid_cnt, 1e-4), 0.0, 1.0)
    models_used = (
        ([RAIW_DETECTOR["model_id"]] if raiw_active and RAIW_DETECTOR is not None else [])
        + [e["model_id"] for e in ENSEMBLE]
        + (["openai/clip-vit-base-patch32"] if CATEGORY_MODEL.available else [])
    )
    return {
        "ai_prob": float(np.clip(ai_prob, 0.0, 1.0)),
        "real_prob": float(np.clip(1.0 - ai_prob, 0.0, 1.0)),
        "disagreement": round(disagreement, 4),
        "model_scores": model_scores,
        "models_used": models_used,
        "deepfake_full_prob": deepfake_full_prob,
        "face_boxes": face_boxes,
        "face_deepfake_scores": face_deepfake_scores,
        "face_general_scores": face_general_scores,
        "face_raiw_scores": face_raiw_scores,
        "face_meta_scores": face_meta_scores,
        "face_detector_type": face_detector_type,
        "region_ai_grid": region_ai_grid,
        "region_boxes": region_boxes,
        "raiw_active": raiw_active,
        "raiw_full_prob": raiw_full_prob,
        "raiw_provider": raiw_provider,
        "raiw_subfamily": raiw_subfamily,
        "raiw_fine_subfamily": raiw_fine_subfamily,
        "raiw_confidence": round(raiw_confidence, 4),
        "raiw_revision": raiw_revision,
        "raiw_patch_heatmap": raiw_patch_heatmap,
        "raiw_suspicious_regions": raiw_suspicious_regions,
        "fusion_meta_used": fusion_meta_used,
        "fusion_meta_prob": round(fusion_meta_prob, 4) if fusion_meta_prob is not None else None,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": "photo_only",
        "device": str(device),
        "static_images_only": True,
        "allowed_formats": sorted(ALLOWED_PIL_FORMATS),
        "features": [
            "clip_zero_shot_category",
            "ai_vs_real",
            "face_swap_deepfake",
            "ai_subject_edit",
            "screenshot_detection",
            "screenshot_plus_ai",
            "document_detection",
            "graphic_detection",
            "fft_frequency_analysis",
            "exif_subifd_gps_camera_safeguard",
            "c2pa_cryptographic_reader",
            "wiltodelta_onnx_v11",
            "raiw_24x24_patch_localization",
            "10_provider_source_attribution",
            "copy_move_clone",
            "jpeg_ghost",
        ],
        "clip_category_classifier": {
            "available": CATEGORY_MODEL.available,
            "source": CATEGORY_MODEL.source,
            "model_id": "openai/clip-vit-base-patch32",
        },
        "raiw_onnx_detector": {
            "available": RAIW_DETECTOR is not None,
            "model_id": "wiltodelta/raiw-source-classify",
            "weight": RAIW_WEIGHT,
        },
        "fusion_meta_classifier": {
            "available": FUSION_META is not None,
            "tag": FUSION_META["tag"] if FUSION_META else None,
            "train_size": FUSION_META["train_size"] if FUSION_META else 0,
            "test_size": FUSION_META["test_size"] if FUSION_META else 0,
            "test_metrics": FUSION_META["test_metrics"] if FUSION_META else {},
        },
        "face_meta_classifier": {
            "available": False,
            "note": "Removed domain-mismatched Hemg MLP; using fixed ViT-v2 (ai_idx=0, 92.93% acc) + Exp-02-21 + wiltodelta ONNX",
        },
        "vit_v2_polarity_fixed": True,
        "models_loaded": (
            [{
                "key": RAIW_DETECTOR["key"],
                "label": RAIW_DETECTOR["label"],
                "model_id": RAIW_DETECTOR["model_id"],
                "role": RAIW_DETECTOR["role"],
                "weight": RAIW_DETECTOR["weight"],
                "source": RAIW_DETECTOR["source"],
            }] if RAIW_DETECTOR is not None else []
        ) + [
            {
                "key": e["key"],
                "label": e["label"],
                "model_id": e["model_id"],
                "role": e["role"],
                "weight": e["weight"],
                "ai_idx": e["ai_idx"],
                "source": e["source"],
            }
            for e in ENSEMBLE
        ],
        "overfit_head_disabled": True,
    }


@app.post("/detect")
def detect_image(file: UploadFile = File(...)):
    try:
        contents = file.file.read()
        file_hash = hashlib.sha256(contents).hexdigest()[:16].upper()
        filename = file.filename or ""
        raw_image = validate_and_read_static_image(file, contents)
        meta = extract_metadata(raw_image, raw_bytes=contents, filename=filename)
        meta["sha256"] = file_hash
        meta["file_size_kb"] = round(len(contents) / 1024.0, 1)
        image = ImageOps.exif_transpose(raw_image).convert("RGB")

        # 1. Parallelized Category + Watermark/Logo + Screenshot + FFT + Ensemble (zero accuracy loss, ~2x faster!)
        fft_metrics = compute_fft_spectral_metrics(image)
        with ThreadPoolExecutor(max_workers=3) as det_pool:
            fut_clip = det_pool.submit(CATEGORY_MODEL.classify, image)
            fut_wm = det_pool.submit(detect_visible_ai_watermarks, image, contents, meta.get("format", "JPEG"))
            fut_ss = det_pool.submit(detect_screenshot, image, meta, filename)
            ens = run_ensemble_detection(image, fft_metrics=fft_metrics)
            clip_res = fut_clip.result()
            vis_wm = fut_wm.result()
            ss = fut_ss.result()

        clip_avail = bool(clip_res.get("available"))
        clip_cat = clip_res.get("category") or "photo"
        clip_conf = float(clip_res.get("confidence") or 0.0)
        clip_scores = clip_res.get("scores") or {}
        clip_subtype = clip_res.get("subtype") or ""
        clip_cat_label = clip_res.get("category_label") or "Photograph"

        ss_prob = float(ss["screenshot_prob"])
        ss_sigs_l = " ".join(ss.get("screenshot_signals") or []).lower()
        explicit_ss = (
            bool(meta.get("screenshot_software_tag"))
            or "filename indicates screenshot" in ss_sigs_l
            or "exact mobile phone screen" in ss_sigs_l
            or "exact desktop display resolution" in ss_sigs_l
        )

        # 2. Extract ensemble metrics
        raw_ai_prob = float(ens["ai_prob"])
        ai_prob = raw_ai_prob
        real_prob = ens["real_prob"]
        disagreement = ens["disagreement"]
        siglip_full = float(ens["model_scores"].get("SigLIP2 AI Detector", ai_prob * 100.0)) / 100.0
        swin_full = float(ens["model_scores"].get("SDXL/Modern Swin Detector", ai_prob * 100.0)) / 100.0
        raiw_active = bool(ens.get("raiw_active"))
        fusion_meta_used = bool(ens.get("fusion_meta_used"))
        raiw_full = float(ens["raiw_full_prob"]) if ens.get("raiw_full_prob") is not None else ai_prob
        raiw_provider = str(ens.get("raiw_provider") or "unknown")
        raiw_provider_label = raiw_provider.replace("_", " ").title() if raiw_provider != "unknown" else ""
        raiw_subfamily = ens.get("raiw_subfamily")

        doc = detect_document_image(image, meta=meta, ss_result=ss, face_count=len(ens["face_boxes"]))
        graphic = detect_non_photo_graphic(image, meta=meta, ss_result=ss, doc_result=doc, face_count=len(ens["face_boxes"]))

        has_visible_ai_wm = bool(vis_wm.get("detected"))
        wm_provider = str(vis_wm.get("provider") or "")
        wm_signals = list(vis_wm.get("signals") or [])
        if has_visible_ai_wm:
            meta["flags"] = list(meta.get("flags") or []) + wm_signals

        # Authentic Mobile / Camera EXIF verification (TruthScan-style content-first override when pixels/logos prove AI!)
        has_c2pa_ai = bool(meta.get("c2pa_ai_provenance"))
        has_ai_sw = bool(meta.get("ai_software_tag"))
        strong_pixel_ai_override = bool(raiw_active and raiw_full >= 0.85 and siglip_full >= 0.80)
        camera_verified = bool(
            meta.get("has_camera_exif")
            and not has_c2pa_ai
            and not has_ai_sw
            and not has_visible_ai_wm
            and not explicit_ss
            and not strong_pixel_ai_override
        )

        # 3. Hybrid Semantic + Forensic Category Resolution (eliminates false Document/Screenshot on photos!)
        is_screenshot_final = False
        is_document_final = False
        is_graphic_final = False

        if not camera_verified:
            if explicit_ss:
                is_screenshot_final = True
            elif clip_avail and clip_cat == "screenshot" and clip_scores.get("screenshot", 0.0) >= 0.44:
                is_screenshot_final = True
            elif ss_prob >= 0.72 and not (clip_avail and (clip_scores.get("photo", 0.0) >= 0.62 or clip_scores.get("graphic", 0.0) >= 0.65)):
                is_screenshot_final = True

            if not is_screenshot_final:
                if clip_avail and clip_cat == "document" and clip_scores.get("document", 0.0) >= 0.45:
                    is_document_final = True
                elif doc["is_document"] and not (clip_avail and clip_scores.get("photo", 0.0) >= 0.55):
                    is_document_final = True

            if not is_screenshot_final and not is_document_final:
                if clip_avail and clip_cat == "graphic" and clip_scores.get("graphic", 0.0) >= 0.55:
                    is_graphic_final = True
                elif graphic["is_graphic"] and not (clip_avail and clip_scores.get("photo", 0.0) >= 0.55):
                    is_graphic_final = True
        else:
            # Even with camera EXIF, allow genuine dense photographed text page only if CLIP ALSO agrees strongly
            if clip_avail and clip_cat == "document" and clip_scores.get("document", 0.0) >= 0.78 and doc["is_document"]:
                is_document_final = True

        # Combine CLIP + heuristic screenshot confidence cleanly
        if is_screenshot_final and clip_avail:
            combined_ss_prob = float(np.clip(max(ss_prob, 0.55 * ss_prob + 0.45 * max(clip_scores.get("screenshot", 0.0), 0.70 if explicit_ss else 0.0)), 0.58, 0.99))
        else:
            combined_ss_prob = ss_prob if not (clip_avail and clip_scores.get("photo", 0.0) >= 0.70 and not explicit_ss) else min(ss_prob, 0.18)

        # Apply strict provenance / visible-AI-watermark / mobile camera safeguard
        camera_safeguard_applied = False
        if has_c2pa_ai or has_visible_ai_wm:
            wm_floor = 0.96 if has_visible_ai_wm else 0.93
            ai_prob = max(ai_prob, wm_floor)
            real_prob = 1.0 - ai_prob
            if has_visible_ai_wm and wm_provider and not raiw_provider_label:
                raiw_provider_label = wm_provider
                if raiw_provider == "unknown":
                    raiw_provider = wm_provider.lower().replace(" ", "_")
        elif has_ai_sw and not is_screenshot_final and not is_document_final:
            ai_prob = min(0.95, max(ai_prob, ai_prob + 0.14))
            real_prob = 1.0 - ai_prob
        elif camera_verified and not is_document_final:
            # Verified mobile/camera photo (including photographed passport prints!): report REAL!
            ai_prob = min(ai_prob, 0.08)
            real_prob = 1.0 - ai_prob
            camera_safeguard_applied = True

        # 4. Splicing, copy-move clone, JPEG ghost, 24x24 patch heatmap & corroborated per-face deepfake analysis
        splicing = compute_splicing_analysis(
            image,
            region_ai_grid=ens["region_ai_grid"],
            region_boxes=ens["region_boxes"],
            global_ai_prob=ai_prob,
            face_boxes=ens["face_boxes"],
            face_deepfake_scores=ens["face_deepfake_scores"],
            face_general_scores=ens["face_general_scores"],
            face_raiw_scores=ens.get("face_raiw_scores"),
            face_meta_scores=ens.get("face_meta_scores"),
            global_deepfake_prob=ens["deepfake_full_prob"],
            face_detector_type=ens["face_detector_type"],
            has_camera_exif=camera_verified,
            suspicious_software=bool(has_ai_sw),
            swin_ai_prob=swin_full,
            c2pa_ai_provenance=has_c2pa_ai,
            raiw_patch_heatmap=ens.get("raiw_patch_heatmap"),
            raiw_suspicious_regions=ens.get("raiw_suspicious_regions"),
        )
        splicing_prob = float(splicing["splicing_prob"])
        face_swap_prob = float(splicing["face_swap_prob"])
        raiw_local_edit_detected = bool(splicing.get("raiw_local_edit"))
        if camera_safeguard_applied:
            face_swap_prob = min(face_swap_prob, 0.10)
            splicing_prob = min(splicing_prob, 0.10)

        # 5. Strict Non-Conflicting Decision Hierarchy & Clean Bar Visibility
        if fusion_meta_used:
            # 1500-image calibrated TinyMLP (98.33-98.67% held-out accuracy):
            # Only flag uncertain in the genuine middle band (0.36..0.55); 98% of Real <= 0.173, 97% of AI >= 0.833!
            models_disagree = False
            full_ai_thresh = 0.55
        elif raiw_active:
            # Smart disagreement: route to Uncertain only on genuine cross-family conflict
            # (never route to Uncertain if a verified C2PA marker or visible AI logo like Gemini sparkle is present!)
            models_disagree = bool(
                not has_c2pa_ai
                and not has_visible_ai_wm
                and not camera_safeguard_applied
                and (
                    (raiw_full <= 0.20 and siglip_full >= 0.85 and swin_full >= 0.85)
                    or (raiw_full >= 0.80 and siglip_full <= 0.15 and swin_full <= 0.15)
                )
            )
            full_ai_thresh = 0.50
        else:
            crop_real_consensus = bool(ai_prob <= 0.28 and swin_full < 0.20 and splicing_prob < 0.25 and not has_c2pa_ai and not has_visible_ai_wm)
            models_disagree = disagreement >= 0.42 and not has_c2pa_ai and not has_visible_ai_wm and not camera_safeguard_applied and not crop_real_consensus
            full_ai_thresh = 0.70

        suspect_face_list = [f for f in splicing["face_details"] if f["status"] == "Deepfake / Swap Suspect"]
        face_swap_triggered = bool(len(suspect_face_list) > 0 and face_swap_prob >= 0.65 and not camera_safeguard_applied)
        ai_edit_triggered = bool(
            not camera_safeguard_applied
            and (splicing_prob >= 0.58 or splicing["copy_move_matches"] >= 32 or (raiw_local_edit_detected and splicing_prob >= 0.54))
        )
        full_ai_triggered = bool(
            not is_screenshot_final
            and not is_document_final
            and not is_graphic_final
            and not camera_safeguard_applied
            and (
                has_c2pa_ai
                or has_visible_ai_wm
                or (
                    not (raiw_local_edit_detected and raiw_full < 0.55)
                    and (ai_prob >= full_ai_thresh or (raiw_active and raiw_full >= 0.72 and not models_disagree))
                    and not models_disagree
                )
            )
        )

        # Embedded AI check specifically for Screenshots (AI + Screenshot BOTH high, Real LOW!)
        screenshot_has_ai = bool(
            is_screenshot_final
            and (
                has_c2pa_ai
                or has_visible_ai_wm
                or face_swap_triggered
                or (raiw_active and raiw_full >= 0.65 and siglip_full >= 0.45)
                or (raw_ai_prob >= 0.68 and swin_full >= 0.52)
                or (siglip_full >= 0.85 and swin_full >= 0.50)
            )
        )
        ai_inside_screenshot_note = ""
        pipeline_steps: List[Dict[str, str]] = []
        active_bars: List[Dict[str, Any]] = []

        if camera_safeguard_applied and not is_document_final:
            image_category = "photo"
            display_category = f"Mobile / Camera Photo ({clip_subtype})" if (clip_avail and clip_subtype) else "Mobile / Camera Photo"
            verdict = "Authentic Real Photo"
            verdict_code = "real"
            confidence = real_prob
            reason = (
                f"Verified {meta.get('camera') or 'camera EXIF'} metadata ({meta.get('camera_exif_strength', 'verified')} "
                f"EXIF, {meta.get('exif_field_count', 0)} sensor tags"
                + (", GPS present" if meta.get("has_gps") else "")
                + ") — confirmed authentic camera photograph."
            )
            manipulation_detail = "Authentic camera capture verified. False AI/Face-Swap/Document triggers suppressed."
            media_guidance = "Camera provenance looks genuine; confirm event date/location context if needed for reporting."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "pass", "detail": display_category},
                {"step": "2. Real vs AI Check", "status": "pass", "detail": f"REAL ({real_prob * 100:.1f}% Authentic Camera)"},
            ]
            active_bars = [
                {"label": "Authentic Real Photo", "percent": round(real_prob * 100.0, 1), "fill": "fill-real", "color": "#059669"},
            ]

        elif is_screenshot_final:
            image_category = "screenshot"
            display_category = ss["screenshot_type"] if ss["screenshot_type"] != "Not a Screenshot" else "Mobile / Desktop Screenshot"
            if screenshot_has_ai:
                verdict = f"AI Image Inside Screenshot ({display_category})"
                verdict_code = "screenshot_ai"
                eff_ai = max(raw_ai_prob, 0.92 if has_c2pa_ai else 0.0, face_swap_prob if face_swap_triggered else 0.0)
                ai_prob = eff_ai
                real_prob = max(0.0, 1.0 - eff_ai)
                confidence = max(combined_ss_prob, eff_ai)
                ai_inside_screenshot_note = (
                    f"Both detected: Screen capture ({combined_ss_prob * 100:.0f}%) AND AI-generated/deepfake content ({eff_ai * 100:.0f}%)."
                    + (" Face-swap signal also flagged inside." if face_swap_triggered else "")
                )
                reason = (
                    "This image is a screenshot containing AI-generated or face-swapped visual content. "
                    "Both Screenshot and AI scores are elevated while Real Camera score stays low."
                )
                manipulation_detail = ai_inside_screenshot_note
                media_guidance = "High Caution: Screenshots strip metadata — request the original image file before publishing."
                pipeline_steps = [
                    {"step": "1. Image Category", "status": "screenshot", "detail": f"{display_category} ({combined_ss_prob * 100:.0f}%)"},
                    {"step": "2. AI Content Check", "status": "fail", "detail": f"AI Detected TRUE ({eff_ai * 100:.1f}%)"},
                    {"step": "3. Face-Swap Check", "status": "warn" if face_swap_triggered else "info", "detail": f"Face-Swap {'TRUE' if face_swap_triggered else 'FALSE'} ({face_swap_prob * 100:.1f}%)"},
                ]
                active_bars = [
                    {"label": "AI-Generated Content Inside", "percent": round(eff_ai * 100.0, 1), "fill": "fill-ai", "color": "#dc2626"},
                    {"label": f"Screenshot ({display_category})", "percent": round(combined_ss_prob * 100.0, 1), "fill": "fill-info", "color": "#0284c7"},
                    {"label": "Authentic Real Camera Photo", "percent": round(real_prob * 100.0, 1), "fill": "fill-real", "color": "#059669"},
                ]
                if face_swap_triggered:
                    active_bars.insert(1, {"label": "Face-Swap / Deepfake Risk", "percent": round(face_swap_prob * 100.0, 1), "fill": "fill-warn", "color": "#b45309"})
            else:
                verdict = f"Authentic Screenshot ({display_category})"
                verdict_code = "screenshot"
                confidence = combined_ss_prob
                # Keep Real Camera score honest (not fake 99% camera photo!), keep AI low!
                ai_prob = min(raw_ai_prob, 0.25)
                real_prob = max(0.0, 1.0 - ai_prob)
                ai_inside_screenshot_note = "Real screen capture UI detected; no strong AI-generated image or face-swap inside."
                reason = (
                    f"Identified as a genuine {display_category.lower()} ({combined_ss_prob * 100:.0f}% confidence). "
                    "No strong AI-generated image or deepfake detected inside the screenshot."
                )
                manipulation_detail = f"{display_category} — {ai_inside_screenshot_note}"
                media_guidance = "Tip: Screenshots lose original camera EXIF — request the original photo file if verifying news media."
                pipeline_steps = [
                    {"step": "1. Image Category", "status": "screenshot", "detail": f"{display_category} ({combined_ss_prob * 100:.0f}%)"},
                    {"step": "2. AI Content Inside", "status": "pass", "detail": f"No Strong AI ({ai_prob * 100:.1f}%)"},
                ]
                active_bars = [
                    {"label": f"Screenshot ({display_category})", "percent": round(combined_ss_prob * 100.0, 1), "fill": "fill-info", "color": "#0284c7"},
                    {"label": "AI Content Inside Screenshot", "percent": round(ai_prob * 100.0, 1), "fill": "fill-ai", "color": "#dc2626"},
                ]

        elif is_document_final and not has_c2pa_ai:
            image_category = "document"
            doc_conf = max(float(doc["document_prob"]), float(clip_scores.get("document", 0.0)) if clip_avail else 0.0)
            display_category = clip_subtype if (clip_avail and clip_cat == "document") else doc["document_type"]
            verdict = f"Document / {display_category}"
            verdict_code = "document"
            confidence = doc_conf
            reason = (
                f"Identified visually as a document/text page ({display_category}). "
                "AI-photo and face-swap checks are skipped so documents are never falsely flagged."
            )
            manipulation_detail = "; ".join(doc["document_signals"][:3]) or f"CLIP category: {clip_cat_label} ({clip_conf * 100:.0f}%)"
            media_guidance = "Use dedicated document/signature forensics for ID cards, receipts, or PDFs rather than a photo AI detector."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "document", "detail": f"{display_category} ({doc_conf * 100:.0f}%)"},
                {"step": "2. AI Photo / Face-Swap", "status": "skip", "detail": "Skipped — image is a document, not a camera photograph"},
            ]
            active_bars = [
                {"label": f"Document Confidence ({display_category})", "percent": round(doc_conf * 100.0, 1), "fill": "fill-info", "color": "#334155"},
            ]

        elif is_graphic_final and not has_c2pa_ai:
            image_category = "other"
            gfx_conf = max(float(graphic["graphic_prob"]), float(clip_scores.get("graphic", 0.0)) if clip_avail else 0.0)
            display_category = clip_subtype if (clip_avail and clip_cat == "graphic") else graphic["graphic_type"]
            verdict = f"Graphic / {display_category}"
            verdict_code = "other"
            confidence = gfx_conf
            reason = (
                f"Identified as a non-photo digital graphic ({display_category}). "
                "Camera-noise AI/deepfake rules do not apply cleanly to logos, posters, charts, or blank canvases."
            )
            manipulation_detail = "; ".join(graphic["graphic_signals"][:3]) or f"CLIP category: {clip_cat_label} ({clip_conf * 100:.0f}%)"
            media_guidance = "Verify the original designer/publisher source for posters, logos, charts, or memes."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "other", "detail": f"{display_category} ({gfx_conf * 100:.0f}%)"},
                {"step": "2. AI Photo / Face-Swap", "status": "skip", "detail": "Skipped — non-photo graphic / poster / logo"},
            ]
            active_bars = [
                {"label": f"Digital Graphic Confidence ({display_category})", "percent": round(gfx_conf * 100.0, 1), "fill": "fill-info", "color": "#6d28d9"},
            ]

        elif full_ai_triggered:
            image_category = clip_cat if clip_avail else "photo"
            display_category = f"{clip_cat_label}" + (f" · {clip_subtype}" if clip_subtype else "") if clip_avail else "Photograph / AI Visual"
            verdict = "AI Generated Image"
            verdict_code = "ai"
            confidence = ai_prob
            reason = (
                f"Visible AI watermark/logo detected ({wm_provider or 'AI Generator'}) — confirmed synthetic AI image."
                if has_visible_ai_wm
                else (
                    "Verified C2PA / algorithmic provenance metadata confirms synthetic AI creation."
                    if has_c2pa_ai
                    else (
                        f"Multi-model ensemble (wiltodelta ONNX + SigLIP2 + Swin) detects synthetic AI generation artifacts"
                        + (f" — likely pipeline: {raiw_provider_label}" + (f" ({raiw_subfamily})" if raiw_subfamily else "") if raiw_provider_label else "")
                        + "."
                    )
                )
            )
            face_step_detail = (
                f"Face-Swap TRUE ({face_swap_prob * 100:.0f}%) — {len(suspect_face_list)} suspect face(s)"
                if face_swap_triggered
                else (
                    f"Face-Swap FALSE ({splicing['face_count']} face(s) checked, peak {face_swap_prob * 100:.0f}%)"
                    if splicing["face_detected"]
                    else "No human face detected in AI image"
                )
            )
            edit_step_detail = (
                f"AI Edit / Addition TRUE ({splicing_prob * 100:.0f}%) — {splicing['edit_classification']}"
                if ai_edit_triggered
                else f"AI Edit / Addition FALSE ({splicing_prob * 100:.0f}% localized risk — full-frame AI)"
            )
            manipulation_detail = f"Full-frame AI | {face_step_detail} | {edit_step_detail}"
            media_guidance = "High Misinformation Risk: Do not publish as authentic photography without verified source proof."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "info", "detail": display_category},
                {"step": "2. AI vs Real", "status": "fail", "detail": f"AI Generated TRUE ({ai_prob * 100:.1f}%)"},
                {"step": "3. Face-Swap Check", "status": "warn" if face_swap_triggered else "info", "detail": face_step_detail},
                {"step": "4. AI Edit / Person Added", "status": "warn" if ai_edit_triggered else "info", "detail": edit_step_detail},
            ]
            active_bars = [
                {"label": "AI Generation Probability", "percent": round(ai_prob * 100.0, 1), "fill": "fill-ai", "color": "#dc2626"},
                {"label": "Authentic Real Photo", "percent": round(real_prob * 100.0, 1), "fill": "fill-real", "color": "#059669"},
            ]
            if face_swap_triggered or face_swap_prob >= 0.35:
                active_bars.insert(1, {"label": "Face-Swap / Deepfake Risk", "percent": round(face_swap_prob * 100.0, 1), "fill": "fill-warn", "color": "#b45309"})
            if float(splicing["human_addition_prob"]) >= 0.35:
                active_bars.insert(1, {"label": "AI-Added Person / Edit Risk", "percent": round(float(splicing["human_addition_prob"]) * 100.0, 1), "fill": "fill-warn", "color": "#d97706"})

        elif face_swap_triggered or ai_edit_triggered:
            image_category = clip_cat if clip_avail else "photo"
            display_category = f"{clip_cat_label}" + (f" · {clip_subtype}" if clip_subtype else "") if clip_avail else "Photograph"
            verdict_code = "edited"
            if face_swap_triggered and ai_edit_triggered:
                verdict = "Face-Swap + AI Edit Detected"
                confidence = max(face_swap_prob, splicing_prob)
                pos_str = ", ".join(f"Face #{f['index']} ({f['position']}: {f['fake_percent']:.0f}%)" for f in suspect_face_list)
                reason = f"Both facial manipulation ({pos_str}) AND localized AI editing/splicing were detected."
            elif face_swap_triggered:
                verdict = "Deepfake / Face-Swap Detected"
                confidence = face_swap_prob
                pos_str = ", ".join(f"Face #{f['index']} ({f['position']}: {f['fake_percent']:.0f}%)" for f in suspect_face_list)
                reason = f"Corroborated face-swap signals detected on: {pos_str}."
            else:
                verdict = "AI Edited / Subject Added / Spliced"
                confidence = splicing_prob
                reason = "Localized AI editing, added person/object, copy-move clone, or splicing contrast detected."
            manipulation_detail = splicing["edit_classification"]
            media_guidance = "Editorial Warning: Partial manipulation or face-swap changes real context. Verify original file."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "info", "detail": display_category},
                {"step": "2. AI vs Real", "status": "info", "detail": f"Not Full AI ({ai_prob * 100:.1f}% AI / {real_prob * 100:.1f}% Real)"},
                {"step": "3. Face-Swap Check", "status": "fail" if face_swap_triggered else "pass", "detail": f"Face-Swap {'TRUE' if face_swap_triggered else 'FALSE'} ({face_swap_prob * 100:.1f}%)"},
                {"step": "4. AI Edit / Person Added", "status": "fail" if ai_edit_triggered else "pass", "detail": f"AI Edit {'TRUE' if ai_edit_triggered else 'FALSE'} ({splicing_prob * 100:.1f}%)"},
            ]
            active_bars = [
                {"label": "Face-Swap / Deepfake Risk", "percent": round(face_swap_prob * 100.0, 1), "fill": "fill-ai" if face_swap_triggered else "fill-warn", "color": "#dc2626" if face_swap_triggered else "#b45309"},
                {"label": "AI-Added Person / Edit Risk", "percent": round(splicing_prob * 100.0, 1), "fill": "fill-ai" if ai_edit_triggered else "fill-warn", "color": "#dc2626" if ai_edit_triggered else "#d97706"},
                {"label": "Full AI Probability", "percent": round(ai_prob * 100.0, 1), "fill": "fill-ai", "color": "#dc2626"},
                {"label": "Unedited Real Probability", "percent": round(max(0.0, 1.0 - max(face_swap_prob, splicing_prob, ai_prob)) * 100.0, 1), "fill": "fill-real", "color": "#059669"},
            ]

        elif ai_prob < (0.36 if fusion_meta_used else 0.34) and not models_disagree and splicing_prob < 0.48:
            image_category = clip_cat if clip_avail else "photo"
            display_category = f"{clip_cat_label}" + (f" · {clip_subtype}" if clip_subtype else "") if clip_avail else "Photograph"
            verdict = "Authentic Real Photo"
            verdict_code = "real"
            confidence = real_prob
            reason = f"Consistent authentic {clip_subtype.lower() if clip_subtype else 'photograph'} ({real_prob * 100:.1f}% Real). No AI generation, face-swap, or edit detected."
            manipulation_detail = "No localized face-swap, AI subject addition, clone edit, or screenshot signature detected."
            media_guidance = "Visual consistency looks authentic; still confirm event date, location, and source context."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "pass", "detail": display_category},
                {"step": "2. Real vs AI Check", "status": "pass", "detail": f"REAL ({real_prob * 100:.1f}% Authentic)"},
            ]
            active_bars = [
                {"label": "Authentic Real Photo", "percent": round(real_prob * 100.0, 1), "fill": "fill-real", "color": "#059669"},
            ]

        else:
            image_category = clip_cat if clip_avail else "photo"
            display_category = f"{clip_cat_label}" + (f" · {clip_subtype}" if clip_subtype else "") if clip_avail else "Mixed / Uncertain"
            verdict = "Uncertain / Needs Fact-Check"
            verdict_code = "uncertain"
            confidence = max(0.45, 1.0 - abs(ai_prob - 0.50))
            if models_disagree:
                reason = (
                    f"Generalist models disagreed significantly (spread {disagreement * 100:.0f}%). "
                    "Rather than guessing wrongly, this image is routed to manual review."
                )
            else:
                reason = (
                    "Mixed forensic signals detected (common with heavy WhatsApp compression, beauty filters, or photographed prints). "
                    "Verify manually rather than relying on one score."
                )
            manipulation_detail = splicing["edit_classification"]
            media_guidance = "Verify via reverse image search, original photographer file, and the breakdown below."
            pipeline_steps = [
                {"step": "1. Image Category", "status": "info", "detail": display_category},
                {"step": "2. Real vs AI Check", "status": "warn", "detail": f"Mixed ({real_prob * 100:.1f}% Real / {ai_prob * 100:.1f}% AI, spread {disagreement * 100:.0f}%)"},
                {"step": "3. Face-Swap Check", "status": "info", "detail": f"Face-Swap FALSE ({face_swap_prob * 100:.1f}%)"},
                {"step": "4. AI Edit Check", "status": "info", "detail": f"Localized Edit Risk ({splicing_prob * 100:.1f}%)"},
            ]
            active_bars = [
                {"label": "Authentic Real Probability", "percent": round(real_prob * 100.0, 1), "fill": "fill-real", "color": "#059669"},
                {"label": "AI Generation Probability", "percent": round(ai_prob * 100.0, 1), "fill": "fill-ai", "color": "#dc2626"},
            ]
            if face_swap_prob >= 0.35:
                active_bars.append({"label": "Face-Swap Risk", "percent": round(face_swap_prob * 100.0, 1), "fill": "fill-warn", "color": "#b45309"})
            if splicing_prob >= 0.35:
                active_bars.append({"label": "Localized Edit Risk", "percent": round(splicing_prob * 100.0, 1), "fill": "fill-warn", "color": "#d97706"})

        # 6. Evidence Summary
        evidence_summary: List[str] = [
            f"Category (CLIP Zero-Shot): {display_category}" + (f" ({clip_conf * 100:.0f}%)" if clip_avail else " (Heuristic Fallback)"),
        ]
        if has_visible_ai_wm:
            evidence_summary.append(
                f"Visible AI Logo/Watermark: {wm_provider or 'Detected'} ({vis_wm.get('confidence', 0.0) * 100:.0f}% conf"
                + (f", gradient={vis_wm.get('gradient_score', 0.0) * 100:.0f}%" if vis_wm.get("gradient_score") else "")
                + ")."
            )
        if has_c2pa_ai:
            gen_tag = f" ({meta.get('c2pa_claim_generator')})" if meta.get("c2pa_claim_generator") else ""
            evidence_summary.append(f"Provenance: Verified C2PA / AI workflow metadata found{gen_tag}.")
        elif meta.get("camera"):
            evidence_summary.append(
                f"Provenance: Camera EXIF ({meta['camera']}, {meta.get('camera_exif_strength', 'partial')}, {meta.get('exif_field_count', 0)} sensor tag(s)"
                + (", GPS" if meta.get("has_gps") else "") + ")."
            )
        else:
            evidence_summary.append("Provenance: No camera EXIF (normal for screenshots, WhatsApp forwards, or AI exports).")

        if raiw_active:
            prov_txt = f"{raiw_provider_label}" + (f" / {raiw_subfamily}" if raiw_subfamily else "") if raiw_provider_label else "Unknown / Open-Set"
            evidence_summary.append(
                f"wiltodelta ONNX v11: {raiw_full * 100:.1f}% AI | Source Attribution={prov_txt} | Localized Patch Edit={'YES' if raiw_local_edit_detected else 'No'}."
            )

        evidence_summary.append(
            f"Frequency Spectrum (2D FFT): High={fft_metrics['high_freq_share'] * 100:.1f}% | Mid={fft_metrics['mid_freq_share'] * 100:.1f}% | Spike={fft_metrics['spectral_spike_score'] * 100:.0f}%"
        )
        if splicing["face_detected"]:
            suspect_n = len(suspect_face_list)
            evidence_summary.append(
                f"Face-Swap Scan: {splicing['face_count']} face(s) via {splicing['face_detector_type']} — {suspect_n} suspect, peak {face_swap_prob * 100:.1f}%."
            )
        if splicing["zone_details"]:
            hi = max(splicing["zone_details"], key=lambda z: z["ai_percent"])
            lo = min(splicing["zone_details"], key=lambda z: z["ai_percent"])
            evidence_summary.append(
                f"Zone Scan ({len(splicing['zone_details'])} crops): High={hi['zone']} ({hi['ai_percent']:.1f}%) | Low={lo['zone']} ({lo['ai_percent']:.1f}%) | Spread={splicing['region_spread'] * 100:.1f}%."
            )
        evidence_summary.append(
            f"Pixel Forensics: JPEG Ghost={splicing['ghost_score'] * 100:.1f}% | Copy-Move Clones={splicing['copy_move_matches']} | Recompression Shield={'ON' if splicing['heavy_recompression'] else 'Normal'}."
        )

        compression_bias_note = (
            "Camera EXIF Verified: Sub-IFD/GPS hardware tags verified — protects mobile photos & photographed passport prints."
            if camera_safeguard_applied
            else (
                "Recompression Shield Active: Heavy JPEG/WhatsApp block structure dampened."
                if splicing.get("heavy_recompression")
                else "Multi-Layer Pipeline: CLIP Category + SigLIP2/Swin + Corroborated Deepfake ViT + 2D FFT + C2PA/EXIF."
            )
        )
        engine_name = (
            f"{len(ENSEMBLE) + (1 if raiw_active else 0) + (1 if clip_avail else 0)}-Model Stack "
            f"(CLIP + {'wiltodelta ONNX + ' if raiw_active else ''}{', '.join(e['key'] for e in ENSEMBLE)}"
            f"{' + 1500-img Calibrated TinyMLP' if fusion_meta_used else ''}) + c2pa-python/Gemini-Logo/FFT"
        )
        overall_auth_pct = round(
            max(0.0, 1.0 - max(ai_prob, splicing_prob, face_swap_prob if face_swap_triggered else 0.0)) * 100.0,
            1,
        )

        return {
            "prediction": verdict,
            "verdict_code": verdict_code,
            "image_category": image_category,
            "display_category": display_category,
            "clip_category": clip_cat,
            "clip_category_label": clip_cat_label,
            "clip_subtype": clip_subtype,
            "clip_confidence": round(clip_conf, 4),
            "clip_scores": clip_scores,
            "active_bars": active_bars,
            "pipeline_steps": pipeline_steps,
            "face_swap_triggered": face_swap_triggered,
            "ai_edit_triggered": ai_edit_triggered,
            "screenshot_has_ai": screenshot_has_ai,
            "camera_safeguard_applied": camera_safeguard_applied,
            "document_detected": is_document_final,
            "document_percent": round(max(float(doc["document_prob"]), float(clip_scores.get("document", 0.0)) if clip_avail else 0.0) * 100.0, 1),
            "document_type": display_category if is_document_final else doc["document_type"],
            "document_signals": doc["document_signals"],
            "graphic_detected": is_graphic_final,
            "graphic_percent": round(max(float(graphic["graphic_prob"]), float(clip_scores.get("graphic", 0.0)) if clip_avail else 0.0) * 100.0, 1),
            "graphic_type": display_category if is_graphic_final else graphic["graphic_type"],
            "graphic_signals": graphic["graphic_signals"],
            "fft_spectral": fft_metrics,
            "confidence": round(confidence, 4),
            "overall_authenticity_percent": overall_auth_pct,
            "ai_percent": round(ai_prob * 100.0, 1),
            "real_percent": round(real_prob * 100.0, 1),
            "manipulation_percent": round(splicing_prob * 100.0, 1),
            "face_swap_percent": round(face_swap_prob * 100.0, 1),
            "human_addition_percent": round(float(splicing["human_addition_prob"]) * 100.0, 1),
            "screenshot_detected": is_screenshot_final,
            "screenshot_percent": round(combined_ss_prob * 100.0, 1),
            "screenshot_type": display_category if is_screenshot_final else ss["screenshot_type"],
            "screenshot_signals": ss["screenshot_signals"],
            "screenshot_metrics": ss["screenshot_metrics"],
            "ai_inside_screenshot_note": ai_inside_screenshot_note,
            "face_detected": bool(splicing["face_detected"]),
            "face_count": int(splicing["face_count"]),
            "face_detector_type": splicing["face_detector_type"],
            "face_details": splicing["face_details"],
            "zone_details": splicing["zone_details"],
            "edit_classification": splicing["edit_classification"],
            "model_scores": ens["model_scores"],
            "models_used": ens["models_used"],
            "model_disagreement_percent": round(disagreement * 100.0, 1),
            "source_provider": raiw_provider,
            "source_provider_label": raiw_provider_label or "Unknown",
            "source_subfamily": raiw_subfamily,
            "source_fine_subfamily": ens.get("raiw_fine_subfamily"),
            "source_confidence": ens.get("raiw_confidence", 0.0),
            "source_model_revision": ens.get("raiw_revision", ""),
            "raiw_local_edit_detected": raiw_local_edit_detected,
            "raiw_suspicious_regions": ens.get("raiw_suspicious_regions", []),
            "fusion_meta_used": fusion_meta_used,
            "fusion_meta_prob": ens.get("fusion_meta_prob"),
            "visible_ai_watermark": vis_wm,
            "ghost_percent": round(float(splicing["ghost_score"]) * 100.0, 1),
            "copy_move_matches": int(splicing["copy_move_matches"]),
            "evidence_summary": evidence_summary,
            "reason": reason,
            "manipulation_detail": manipulation_detail,
            "mass_media_guidance": media_guidance,
            "compression_bias_note": compression_bias_note,
            "public_explainer": (
                f"Summary ({verdict}): Category={display_category} | "
                f"FFT Spike={fft_metrics['spectral_spike_score'] * 100:.0f}% | "
                f"SHA-256={file_hash}."
            ),
            "detection_type": engine_name,
            "metadata": meta,
            "heatmap_b64": splicing["heatmap_b64"],
            "crops_scanned": len(ens["region_boxes"]),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if os.path.isdir(FRONTEND_DIR):
    @app.get("/")
    def serve_index():
        return FileResponse(os.path.join(FRONTEND_DIR, "avi.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="frontend")


if __name__ == "__main__":
    import socket
    import sys
    import uvicorn

    bind_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    if not os.environ.get("PORT"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", SERVER_PORT)) == 0:
                print(
                    f"--> [INFO] Port {SERVER_PORT} is already running!\n"
                    f"--> Stop the older Python server (Ctrl+C) and re-run python app.py to load the new stack."
                )
                sys.exit(0)

    print(f"--> Starting Detector AI (1500-img Fusion + wiltodelta ONNX + Gemini Logo + c2pa-python) at http://{bind_host}:{SERVER_PORT}")
    uvicorn.run(app, host=bind_host, port=SERVER_PORT)
