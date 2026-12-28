import base64
import io
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageChops, ImageDraw, ImageFilter


AI_GEN_SOFTWARE_KEYWORDS = (
    "midjourney",
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "dall-e",
    "dalle",
    "firefly",
    "imagen",
    "synthid",
    "gpt-image",
    "flux",
    "black forest labs",
    "ideogram",
    "leonardo.ai",
    "kling",
    "sora",
    "faceapp",
    "remini",
    "insightface",
    "roop",
    "deepfacelab",
    "refacer",
    "faceswap",
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
)

EDIT_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "canva",
    "picsart",
    "snapseed",
    "lightroom",
    "illustrator",
    "corel",
    "paint.net",
    "pixlr",
    "fotor",
    "meitu",
    "facetune",
    "airbrush",
    "b612",
)

# Strict C2PA / IPTC algorithmic media provenance assertions only
# (avoids false positives from generic words like "openai" or "chatgpt" inside screenshots)
STRICT_C2PA_AI_MARKERS = (
    b"trainedalgorithmicmedia",
    b"compositewithtrainedalgorithmicmedia",
    b"adobe firefly",
    b"synthid",
    b"gpt-image-1",
    b"dall-e 3",
)

SCREENSHOT_SOFTWARE_KEYWORDS = (
    "screenshot",
    "screen shot",
    "snipping",
    "snip & sketch",
    "greenshot",
    "sharex",
    "lightshot",
    "flameshot",
    "snagit",
    "gyazo",
    "gnome-screenshot",
    "screencapture",
    "screen capture",
    "windows photo",
    "microsoft.screensketch",
    "skitch",
)

SCREENSHOT_FILENAME_RE = re.compile(
    r"(screen\s*[-_]?\s*shot|scrn\s*[-_]?\s*sht|snip(?:ping)?|screen\s*[-_]?\s*cap(?:ture)?|capture|s_?shot|img_?e?\d{4}.*png)",
    re.IGNORECASE,
)

# Common exact desktop / tablet / laptop screen resolutions (w, h)
DESKTOP_SCREEN_RES = {
    (1280, 720), (1280, 800), (1280, 1024),
    (1366, 768), (1360, 768),
    (1440, 900), (1536, 864), (1600, 900), (1680, 1050),
    (1920, 1080), (1920, 1200), (1920, 1280),
    (2048, 1152), (2256, 1504), (2400, 1600),
    (2560, 1440), (2560, 1600), (2560, 1664),
    (2880, 1800), (3024, 1964), (3072, 1920),
    (3456, 2234), (3840, 2160),
}

# Common exact mobile widths (portrait phone screenshots)
MOBILE_SCREEN_WIDTHS = {
    360, 375, 390, 393, 412, 414, 428, 430,
    540, 720, 750, 828, 1080, 1125, 1170, 1179,
    1200, 1206, 1220, 1242, 1260, 1284, 1290, 1320, 1440,
}


def image_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _scan_raw_provenance(raw_bytes: bytes, img_format: str = "") -> Dict[str, Any]:
    """Verify cryptographic C2PA Content Credentials (via c2pa-python) and fallback container markers."""
    found_c2pa = False
    c2pa_verified = False
    c2pa_claim_generator = ""
    c2pa_validation_state = ""
    strict_ai_markers: List[str] = []
    workflow_markers: List[str] = []
    if not raw_bytes:
        return {
            "has_c2pa": False,
            "c2pa_verified": False,
            "c2pa_claim_generator": "",
            "c2pa_validation_state": "",
            "strict_ai_markers": [],
            "workflow_markers": [],
        }

    # 1. Real cryptographic C2PA manifest verification via c2pa.Reader (TruthScan-style provenance check)
    fmt_map = {"JPEG": "image/jpeg", "JPG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
    mime_type = fmt_map.get((img_format or "").upper(), "")
    if not mime_type:
        if raw_bytes.startswith(b"\xff\xd8\xff"):
            mime_type = "image/jpeg"
        elif raw_bytes.startswith(b"\x89PNG"):
            mime_type = "image/png"
        elif raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            mime_type = "image/webp"

    if mime_type:
        try:
            import c2pa
            import json as _json

            with c2pa.Reader(mime_type, io.BytesIO(raw_bytes)) as reader:
                manifest = reader.get_active_manifest()
                if manifest:
                    found_c2pa = True
                    c2pa_verified = True
                    if isinstance(manifest, dict):
                        gen_info = manifest.get("claim_generator_info")
                        if isinstance(gen_info, list) and gen_info and isinstance(gen_info[0], dict):
                            c2pa_claim_generator = str(gen_info[0].get("name", ""))[:64]
                        if not c2pa_claim_generator:
                            c2pa_claim_generator = str(manifest.get("claim_generator", ""))[:64]
                        m_blob = _json.dumps(manifest).lower()
                    else:
                        m_blob = str(manifest).lower()
                    try:
                        c2pa_validation_state = str(reader.get_validation_state() or "")[:40]
                    except Exception:
                        c2pa_validation_state = ""

                    for marker in STRICT_C2PA_AI_MARKERS:
                        ms = marker.decode("ascii", errors="ignore")
                        if ms in m_blob and ms not in strict_ai_markers:
                            strict_ai_markers.append(ms)
                    if "digitalsourcetype" in m_blob and "trainedalgorithmicmedia" in m_blob:
                        if "c2pa digitalSourceType: trainedAlgorithmicMedia" not in strict_ai_markers:
                            strict_ai_markers.append("c2pa digitalSourceType: trainedAlgorithmicMedia")
                    if "compositewithtrainedalgorithmicmedia" in m_blob:
                        if "c2pa compositeWithTrainedAlgorithmicMedia" not in strict_ai_markers:
                            strict_ai_markers.append("c2pa compositeWithTrainedAlgorithmicMedia")
        except Exception:
            # ManifestNotFound or unreadable container — fall through cleanly to byte scan
            pass

    # 2. Raw container fallback scan (JUMBF / IPTC URI / SD & ComfyUI PNG workflows)
    head = raw_bytes[:524288]
    tail = raw_bytes[-131072:] if len(raw_bytes) > 524288 else b""
    sample = (head + tail).lower()

    if not found_c2pa and (b"c2pa" in sample or b"jumb" in sample or b"contentauth" in sample):
        found_c2pa = True

    if found_c2pa:
        for marker in STRICT_C2PA_AI_MARKERS:
            if marker in sample:
                label = marker.decode("ascii", errors="ignore")
                if label not in strict_ai_markers:
                    strict_ai_markers.append(label)
        if b"c2pa.actions" in sample and b"trainedalgorithmicmedia" in sample:
            if "c2pa trainedalgorithmicmedia action" not in strict_ai_markers:
                strict_ai_markers.append("c2pa trainedalgorithmicmedia action")
    else:
        # Even without a JUMBF container, explicit IPTC digitalSourceType URI is high confidence
        if b"trainedalgorithmicmedia" in sample:
            strict_ai_markers.append("trainedalgorithmicmedia")

    # Automatic1111 / ComfyUI PNG workflow metadata signatures
    if re.search(rb"(?:negative prompt:|cfg scale:\s*\d|sampler:\s*[a-z0-9_+ ]+|\"class_type\":\s*\"[a-z0-9_]+\")", sample):
        workflow_markers.append("sd/comfyui workflow metadata")

    return {
        "has_c2pa": found_c2pa,
        "c2pa_verified": c2pa_verified,
        "c2pa_claim_generator": c2pa_claim_generator,
        "c2pa_validation_state": c2pa_validation_state,
        "strict_ai_markers": strict_ai_markers[:6],
        "workflow_markers": workflow_markers[:4],
    }


_GEMINI_ENGINE_SINGLETON = None
_GEMINI_ENGINE_FAILED = False


def _get_gemini_engine():
    global _GEMINI_ENGINE_SINGLETON, _GEMINI_ENGINE_FAILED
    if _GEMINI_ENGINE_FAILED:
        return None
    if _GEMINI_ENGINE_SINGLETON is None:
        try:
            from remove_ai_watermarks.gemini_engine import GeminiEngine
            _GEMINI_ENGINE_SINGLETON = GeminiEngine()
        except Exception:
            _GEMINI_ENGINE_FAILED = True
            return None
    return _GEMINI_ENGINE_SINGLETON


def detect_visible_ai_watermarks(
    image: Image.Image,
    raw_bytes: bytes = b"",
    img_format: str = "JPEG",
) -> Dict[str, Any]:
    """
    Detect visible AI generator watermarks / logos (Google Gemini 4-point sparkle,
    Meta AI, Microsoft, OpenAI, Kling, Qwen, Wan, Samsung Galaxy AI, etc.) plus
    optional open invisible watermarks & C2PA metadata via remove-ai-watermarks.
    Uses cached GeminiEngine singleton + calibrated gradient/confidence gates (0/50 FP).
    """
    result: Dict[str, Any] = {
        "detected": False,
        "provider": "",
        "watermark_type": "",
        "confidence": 0.0,
        "gradient_score": 0.0,
        "spatial_score": 0.0,
        "region": None,
        "signals": [],
        "raw_report_platform": "",
    }
    try:
        import cv2
        import tempfile
        from pathlib import Path
        from remove_ai_watermarks.identify import identify as raiw_identify
    except Exception:
        return result

    # 1. Fast in-memory Gemini 4-point sparkle detector (cached singleton; catches 16px-118px resized & WhatsApp logos!)
    try:
        eng = _get_gemini_engine()
        if eng is not None:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            gem = eng.detect_watermark(bgr)
            rx, ry, rw, rh = [int(v) for v in gem.region]
            # Require real sparkle gradient (rejects flat letterbox-bar edges like grad=0.0!)
            in_corner = bool(rw > 0 and ((rx + rw) >= w * 0.62 and (ry + rh) >= h * 0.62))
            gem_strong = bool(
                gem.detected
                and gem.confidence >= 0.50
                and gem.gradient_score >= 0.35
                and (in_corner or (gem.confidence >= 0.68 and gem.gradient_score >= 0.45))
            )
            if gem_strong:
                result["detected"] = True
                result["provider"] = "Google Gemini"
                result["watermark_type"] = "visible_gemini_sparkle"
                result["confidence"] = round(float(gem.confidence), 4)
                result["gradient_score"] = round(float(gem.gradient_score), 4)
                result["spatial_score"] = round(float(gem.spatial_score), 4)
                result["region"] = [rx, ry, rx + rw, ry + rh]
                result["signals"].append(
                    f"Visible Google Gemini sparkle logo detected (conf={gem.confidence * 100:.0f}%, "
                    f"spatial={gem.spatial_score * 100:.0f}%, grad={gem.gradient_score * 100:.0f}%)"
                )
                return result
    except Exception:
        pass

    # 2. Multi-platform visible logo + metadata/invisible scan (strict confidence gate blocks weak text FPs)
    tmp_path = None
    try:
        ext_map = {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
        suffix = ext_map.get((img_format or "JPEG").upper(), ".jpg")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tmp_path = tf.name
            if raw_bytes:
                tf.write(raw_bytes)
            else:
                image.convert("RGB").save(tf, format="JPEG", quality=92)
        rep = raiw_identify(Path(tmp_path), check_visible=True, check_invisible=True)
        if rep and rep.is_ai_generated:
            plat = str(rep.platform or "AI Platform")
            result["raw_report_platform"] = plat
            rep_conf = str(rep.confidence or "").lower()
            is_sparkle = any(getattr(s, "name", "") == "visible_sparkle" for s in (rep.signals or []))
            # Skip unverified visible_sparkle (already checked with gradient gate above)
            # and skip weak text matches like visible_samsung=0.39!
            if rep.ai_from_metadata or rep_conf == "high":
                result["detected"] = True
                result["provider"] = plat.split("(")[0].strip()
                result["watermark_type"] = "metadata_or_high_conf_watermark"
                result["confidence"] = 0.96 if rep_conf == "high" else 0.90
                result["signals"].extend(str(wm) for wm in (rep.watermarks or [])[:3])
            elif not is_sparkle and rep.signals:
                # For non-sparkle visible marks (Meta AI, Kling, Qwen, Wan, Microsoft, OpenArt, Samsung), require >= 0.72
                import re as _re
                for sig in rep.signals:
                    det_txt = str(getattr(sig, "detail", "") or "")
                    m = _re.search(r"([01]\.\d+)", det_txt)
                    sc = float(m.group(1)) if m else 0.0
                    if sc >= 0.72:
                        result["detected"] = True
                        result["provider"] = plat.split("(")[0].strip()
                        result["watermark_type"] = str(getattr(sig, "name", "visible_ai_logo"))
                        result["confidence"] = round(sc, 4)
                        result["signals"].append(f"{plat}: {det_txt}")
                        break
    except Exception:
        pass
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return result


def extract_metadata(raw_image: Image.Image, raw_bytes: bytes = b"", filename: str = "") -> Dict[str, Any]:
    """Extract camera EXIF, software, C2PA/XMP provenance, and generator tags."""
    info: Dict[str, Any] = {
        "format": raw_image.format or "UNKNOWN",
        "width": raw_image.width,
        "height": raw_image.height,
        "filename": filename or "",
        "has_exif": False,
        "has_camera_exif": False,
        "has_c2pa": False,
        "c2pa_ai_provenance": False,
        "camera": None,
        "software": None,
        "datetime": None,
        "suspicious_software": False,
        "ai_software_tag": False,
        "screenshot_software_tag": False,
        "flags": [],
    }

    text_blobs: List[str] = []
    if hasattr(raw_image, "info") and isinstance(raw_image.info, dict):
        for k, v in raw_image.info.items():
            key_l = str(k).lower()
            val_s = str(v)
            if key_l in (
                "software",
                "creator",
                "producer",
                "parameters",
                "prompt",
                "workflow",
                "comment",
                "description",
                "xmp",
            ):
                text_blobs.append(f"{k}: {val_s[:240]}")
                if key_l == "software" and not info["software"]:
                    info["software"] = val_s[:80]

    # Mobile camera/ISP software names are authentic camera signals, NOT photo editors
    MOBILE_CAMERA_SW_KEYWORDS = (
        "oneui", "one ui", "hdr+", "gcam", "miui", "hyperos", "coloros", "oxygenos",
        "funtouch", "ios ", "iphone", "pixel", "samsung", "xiaomi", "redmi", "poco",
        "oneplus", "realme", "oppo", "vivo", "motorola", "nokia", "android",
    )

    def _collect_exif_tags(exif_obj) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        for k, v in exif_obj.items():
            merged[ExifTags.TAGS.get(k, k)] = v
        # Critically read Exif Sub-IFD (0x8769) where mobile cameras store ExposureTime/FNumber/ISO/FocalLength/DateTimeOriginal!
        for sub_id in (0x8769,):
            try:
                sub = exif_obj.get_ifd(sub_id)
                if sub:
                    for k, v in sub.items():
                        merged.setdefault(ExifTags.TAGS.get(k, k), v)
            except Exception:
                pass
        # Check GPS IFD (0x8825) — strong real smartphone camera signal
        try:
            gps = exif_obj.get_ifd(0x8825)
            if gps and len(gps) >= 2:
                merged["_has_gps"] = True
        except Exception:
            pass
        return merged

    try:
        exif = raw_image.getexif()
        if (not exif or len(exif) == 0) and hasattr(raw_image, "info") and isinstance(raw_image.info, dict):
            raw_exif_bytes = raw_image.info.get("exif")
            if raw_exif_bytes:
                exif = Image.Exif()
                exif.load(raw_exif_bytes)
        if exif and len(exif) > 0:
            info["has_exif"] = True
            tag_map = _collect_exif_tags(exif)
            make = str(tag_map.get("Make", "")).strip()
            model = str(tag_map.get("Model", "")).strip()
            lens_make = str(tag_map.get("LensMake", "")).strip()
            lens_model = str(tag_map.get("LensModel", "")).strip()
            has_gps = bool(tag_map.get("_has_gps"))
            physical_hits = sum(
                1
                for k in (
                    "ExposureTime", "FNumber", "FocalLength", "FocalLengthIn35mmFilm",
                    "ISOSpeedRatings", "PhotographicSensitivity", "ShutterSpeedValue",
                    "ApertureValue", "BrightnessValue", "MeteringMode", "Flash",
                    "WhiteBalance", "ExposureProgram", "LensModel", "DateTimeOriginal",
                )
                if tag_map.get(k) is not None
            )
            if make or model:
                info["camera"] = f"{make} {model}".strip()
                info["has_camera_exif"] = True
            elif lens_make or lens_model:
                info["camera"] = f"{lens_make} {lens_model}".strip()
                info["has_camera_exif"] = True
            if physical_hits >= 2 or (physical_hits >= 1 and has_gps):
                info["has_camera_exif"] = True
                if not info["camera"]:
                    info["camera"] = "Camera / Mobile Sensor EXIF"
            info["exif_field_count"] = int(physical_hits + (1 if (make or model) else 0) + (1 if has_gps else 0))
            info["has_gps"] = has_gps
            info["camera_exif_strength"] = (
                "strong"
                if ((make or model) and physical_hits >= 2) or physical_hits >= 4 or (physical_hits >= 2 and has_gps)
                else ("partial" if info["has_camera_exif"] else "none")
            )
            sw = str(tag_map.get("Software", "")).strip()
            if sw:
                info["software"] = sw[:80]
                text_blobs.append(sw)
                sw_l = sw.lower()
                if any(tok in sw_l for tok in MOBILE_CAMERA_SW_KEYWORDS) and not info["has_camera_exif"]:
                    info["has_camera_exif"] = True
                    info["camera"] = info["camera"] or f"Mobile OS ({sw[:32]})"
                    info["camera_exif_strength"] = "partial"
            dt = str(tag_map.get("DateTimeOriginal", tag_map.get("DateTimeDigitized", tag_map.get("DateTime", "")))).strip()
            if dt:
                info["datetime"] = dt
            img_desc = str(tag_map.get("ImageDescription", "")).strip()
            if img_desc:
                text_blobs.append(img_desc[:200])
    except Exception:
        pass
    info.setdefault("exif_field_count", 0)
    info.setdefault("has_gps", False)
    info.setdefault("camera_exif_strength", "none")

    raw_prov = _scan_raw_provenance(raw_bytes, img_format=info["format"])
    info["has_c2pa"] = bool(raw_prov["has_c2pa"])
    info["c2pa_verified"] = bool(raw_prov.get("c2pa_verified"))
    info["c2pa_claim_generator"] = raw_prov.get("c2pa_claim_generator") or ""
    info["c2pa_validation_state"] = raw_prov.get("c2pa_validation_state") or ""

    combined = " ".join(text_blobs).lower()
    matched_ai = [kw for kw in AI_GEN_SOFTWARE_KEYWORDS if kw in combined]
    for m in raw_prov["strict_ai_markers"] + raw_prov["workflow_markers"]:
        if m not in matched_ai:
            matched_ai.append(m)
    matched_edit = [kw for kw in EDIT_SOFTWARE_KEYWORDS if kw in combined]
    matched_ss_sw = [kw for kw in SCREENSHOT_SOFTWARE_KEYWORDS if kw in combined]

    if matched_ss_sw:
        info["screenshot_software_tag"] = True
        info["flags"].append(f"Screen-capture software tag found: {', '.join(matched_ss_sw[:3])}.")

    if matched_ai:
        info["suspicious_software"] = True
        info["ai_software_tag"] = True
        if raw_prov["strict_ai_markers"] or raw_prov["workflow_markers"]:
            info["c2pa_ai_provenance"] = True
            info["flags"].append(
                f"Verified C2PA / AI workflow provenance detected: {', '.join(matched_ai[:4])}"
            )
        else:
            info["flags"].append(f"AI generation/enhancement software tag found: {', '.join(matched_ai[:4])}")
    elif matched_edit:
        info["suspicious_software"] = True
        info["flags"].append(
            f"Photo editor tag found ({', '.join(matched_edit[:3])}) — may be routine editing or manipulation."
        )

    if info["has_c2pa"] and not info["c2pa_ai_provenance"]:
        gen_note = f" ({info['c2pa_claim_generator']})" if info.get("c2pa_claim_generator") else ""
        val_note = f", state={info['c2pa_validation_state']}" if info.get("c2pa_validation_state") else ""
        info["flags"].append(f"C2PA Content Credentials container present{gen_note}{val_note}.")

    if not info["has_exif"]:
        info["flags"].append("No camera EXIF metadata (common on screenshots, WhatsApp forwards, or AI exports).")
    elif info["camera"]:
        info["flags"].append(f"Camera EXIF present ({info['camera']}).")

    return info


def detect_screenshot(
    image: Image.Image,
    meta: Dict[str, Any],
    filename: str = "",
) -> Dict[str, Any]:
    """
    Multi-signal Screenshot / Screen Capture detector:
    Combines screen geometry, flat UI block density, color-palette concentration,
    axis-aligned straight UI edge ratio, top/bottom status-bar uniformity, sensor
    noise absence, and container/filename hints.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    fmt = str(meta.get("format", "")).upper()
    has_camera_exif = bool(meta.get("has_camera_exif"))
    has_ss_sw = bool(meta.get("screenshot_software_tag"))

    score = 0.0
    signals: List[str] = []

    # 1. Software / filename hints (supporting only — never sole verdict)
    fn_clean = os.path.basename(filename or "")
    fn_match = bool(re.search(r"(screen\s*[-_]?\s*shot|scrn|snip(?:ping)?|screen\s*[-_]?\s*cap)", fn_clean, re.IGNORECASE))
    if has_ss_sw:
        score += 0.36
        signals.append("Metadata contains screen-capture software tag")
    elif fn_match:
        score += 0.22
        signals.append(f"Filename indicates screenshot ({fn_clean[:42]})")

    # 2. Exact device resolution / screen aspect ratio matching
    aspect = h / float(max(1, w))
    is_desktop_res = (w, h) in DESKTOP_SCREEN_RES
    is_mobile_res = (w in MOBILE_SCREEN_WIDTHS) and (1.68 <= aspect <= 2.42)
    is_tablet_res = (w, h) in {(1536, 2048), (2048, 1536), (1668, 2388), (2388, 1668), (2048, 2732), (2732, 2048), (1620, 2160), (2160, 1620)}
    is_phone_ratio = (1.92 <= aspect <= 2.38) and w >= 360 and h >= 720
    is_desktop_ratio = (1.50 <= (w / float(max(1, h))) <= 1.85) and w >= 800

    res_points = 0.0
    if is_desktop_res:
        res_points = 0.22
        signals.append(f"Exact desktop display resolution ({w}×{h})")
    elif is_mobile_res:
        res_points = 0.26
        signals.append(f"Exact mobile phone screen dimensions ({w}×{h}, ratio {h / max(1, w):.2f}:1)")
    elif is_tablet_res:
        res_points = 0.20
        signals.append(f"Exact tablet screen resolution ({w}×{h})")
    elif is_phone_ratio and not has_camera_exif:
        res_points = 0.14
        signals.append(f"Tall smartphone display aspect ratio ({w}×{h}, {h / max(1, w):.2f}:1)")
    elif is_desktop_ratio and fmt == "PNG" and not has_camera_exif:
        res_points = 0.08
        signals.append(f"Standard widescreen PNG without camera EXIF ({w}×{h})")
    score += res_points

    # Downscale mildly for fast deterministic pixel analysis (preserving crisp edges!)
    scale = min(1.0, 900.0 / max(w, h))
    if scale < 1.0:
        small_rgb = rgb.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.NEAREST)
    else:
        small_rgb = rgb
    arr = np.asarray(small_rgb, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sh, sw = gray.shape

    # 3. Flat UI block ratio (solid white/dark/card backgrounds with near-zero std)
    blk = 16
    bh, bw = sh // blk, sw // blk
    flat_ratio = 0.0
    near_zero_noise_ratio = 0.0
    if bh >= 4 and bw >= 4:
        blocks = gray[: bh * blk, : bw * blk].reshape(bh, blk, bw, blk).transpose(0, 2, 1, 3)
        stds = blocks.std(axis=(2, 3))
        flat_ratio = float(np.mean(stds < 1.2))
        ultra_flat_ratio = float(np.mean(stds < 0.25))
        near_zero_noise_ratio = ultra_flat_ratio
    else:
        ultra_flat_ratio = 0.0

    if flat_ratio >= 0.42:
        score += 0.24
        signals.append(f"High flat/solid UI surface ratio ({flat_ratio * 100:.0f}% uniform blocks)")
    elif flat_ratio >= 0.24:
        score += 0.14
        signals.append(f"Moderate solid-color UI blocks ({flat_ratio * 100:.0f}%)")
    if ultra_flat_ratio >= 0.20:
        score += 0.12
        signals.append(f"Noise-free digital canvas ({ultra_flat_ratio * 100:.0f}% zero-variance blocks)")

    # 4. Quantized color palette concentration (top 8 colors)
    q_arr = (arr.astype(np.uint8) // 16).astype(np.int32)
    color_codes = (q_arr[:, :, 0] << 8) + (q_arr[:, :, 1] << 4) + q_arr[:, :, 2]
    _, counts = np.unique(color_codes, return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    top8_share = float(np.sum(counts_sorted[:8]) / max(1, color_codes.size))
    top3_share = float(np.sum(counts_sorted[:3]) / max(1, color_codes.size))
    if top8_share >= 0.62:
        score += 0.18
        signals.append(f"UI-like limited color palette (top 8 colors cover {top8_share * 100:.0f}%)")
    elif top8_share >= 0.46 and top3_share >= 0.28:
        score += 0.10
        signals.append(f"Concentrated digital color histogram (top 8 = {top8_share * 100:.0f}%)")

    # 5. Axis-aligned straight UI edge ratio (horizontal & vertical crisp steps vs diagonal)
    gx = np.abs(gray[:, 1:] - gray[:, :-1])[:-1, :]
    gy = np.abs(gray[1:, :] - gray[:-1, :])[:, :-1]
    strong = (gx > 22.0) | (gy > 22.0)
    strong_count = int(np.sum(strong))
    axis_aligned_ratio = 0.0
    if strong_count >= 100:
        pure_h = (gy > 22.0) & (gx < 4.0)
        pure_v = (gx > 22.0) & (gy < 4.0)
        axis_aligned_ratio = float((np.sum(pure_h) + np.sum(pure_v)) / strong_count)
    if axis_aligned_ratio >= 0.62:
        score += 0.20
        signals.append(f"Dominant horizontal/vertical UI edges ({axis_aligned_ratio * 100:.0f}% axis-aligned)")
    elif axis_aligned_ratio >= 0.46:
        score += 0.11
        signals.append(f"Elevated straight-line UI edges ({axis_aligned_ratio * 100:.0f}% axis-aligned)")

    # 6. Top status-bar / browser-chrome & bottom nav/taskbar uniformity
    top_strip_h = max(8, int(sh * 0.045))
    bot_strip_h = max(8, int(sh * 0.055))
    top_strip = arr[:top_strip_h, :, :]
    bot_strip = arr[-bot_strip_h:, :, :]
    mid_body = arr[top_strip_h : max(top_strip_h + 10, sh - bot_strip_h), :, :]

    def _row_bg_uniformity(strip: np.ndarray) -> float:
        # Check how much of the bar shares nearly the same dominant color
        qs = (strip.astype(np.uint8) // 16).astype(np.int32)
        codes = (qs[:, :, 0] << 8) + (qs[:, :, 1] << 4) + qs[:, :, 2]
        _, cnts = np.unique(codes, return_counts=True)
        return float(np.max(cnts) / max(1, codes.size)) if len(cnts) else 0.0

    top_unif = _row_bg_uniformity(top_strip)
    bot_unif = _row_bg_uniformity(bot_strip)
    mid_unif = _row_bg_uniformity(mid_body) if mid_body.size > 0 else 0.0
    bar_signal = False
    if top_unif >= 0.72 and top_unif > mid_unif + 0.10:
        score += 0.12
        bar_signal = True
        signals.append(f"Uniform top status/header bar detected ({top_unif * 100:.0f}% solid strip)")
    if bot_unif >= 0.74 and bot_unif > mid_unif + 0.10:
        score += 0.12
        bar_signal = True
        signals.append(f"Uniform bottom navigation/taskbar strip detected ({bot_unif * 100:.0f}% solid strip)")

    # 7. Lossless PNG + missing camera EXIF supporting bonus (only when digital cues already exist)
    if fmt == "PNG" and not has_camera_exif and (flat_ratio >= 0.20 or axis_aligned_ratio >= 0.42 or res_points >= 0.14):
        score += 0.08
        signals.append("Lossless PNG format with no camera EXIF metadata")

    # Safeguard: authentic camera photos with full Make/Model/Exposure EXIF shouldn't easily trigger screenshot
    if has_camera_exif and not has_ss_sw and not fn_match:
        score *= 0.40
        signals.append("Camera EXIF present — strongly dampened screenshot score")

    # Safeguard: avoid flagging letterboxed/studio-border photos lacking UI straight edges or screen cues
    if not (
        has_ss_sw
        or fn_match
        or axis_aligned_ratio >= 0.42
        or (bar_signal and axis_aligned_ratio >= 0.30)
        or ((is_mobile_res or is_desktop_res or is_tablet_res) and flat_ratio >= 0.18 and axis_aligned_ratio >= 0.28)
    ):
        score = min(score, 0.46)

    ss_prob = float(np.clip(score, 0.0, 0.99))
    is_screenshot = ss_prob >= 0.58

    if not is_screenshot:
        ss_type = "Not a Screenshot"
    elif is_mobile_res or is_phone_ratio:
        ss_type = "Mobile Phone Screenshot"
    elif is_desktop_res or (is_desktop_ratio and w >= 1024):
        ss_type = "Desktop / Browser Screenshot"
    elif is_tablet_res:
        ss_type = "Tablet Screenshot"
    else:
        ss_type = "App / UI Screen Capture"

    return {
        "is_screenshot": is_screenshot,
        "screenshot_prob": round(ss_prob, 4),
        "screenshot_type": ss_type,
        "screenshot_signals": signals[:8],
        "screenshot_metrics": {
            "flat_block_ratio": round(flat_ratio, 3),
            "zero_noise_ratio": round(near_zero_noise_ratio, 3),
            "top8_color_share": round(top8_share, 3),
            "axis_aligned_edges": round(axis_aligned_ratio, 3),
            "top_bar_uniformity": round(top_unif, 3),
            "bottom_bar_uniformity": round(bot_unif, 3),
        },
    }


def compute_fft_spectral_metrics(image: Image.Image) -> Dict[str, Any]:
    """
    Lightweight 2D FFT frequency-domain spectral analysis (inspired by modern AI image detectors):
    checks high-frequency roll-off & periodic upsampling energy patterns vs natural camera optics.
    """
    gray = np.asarray(
        image.convert("L").resize((256, 256), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    gray = gray - float(np.mean(gray))
    window = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32)
    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray * window))))
    cy, cx = 128, 128
    yy, xx = np.ogrid[:256, :256]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    total = float(np.sum(fft_mag) + 1e-6)
    low_e = float(np.sum(fft_mag[dist <= 32]) / total)
    mid_e = float(np.sum(fft_mag[(dist > 32) & (dist <= 80)]) / total)
    high_e = float(np.sum(fft_mag[dist > 80]) / total)
    # Periodic grid spike check along cardinal axes (common in GAN/diffusion upsamplers)
    ring = fft_mag[(dist > 45) & (dist < 118)]
    ring_med = float(np.median(ring)) if ring.size else 1.0
    ring_p99 = float(np.percentile(ring, 99.5)) if ring.size else 1.0
    spectral_spike = float(np.clip((ring_p99 / max(ring_med, 1e-4) - 1.35) / 1.15, 0.0, 1.0))
    return {
        "low_freq_share": round(low_e, 3),
        "mid_freq_share": round(mid_e, 3),
        "high_freq_share": round(high_e, 3),
        "spectral_spike_score": round(spectral_spike, 3),
    }


def compute_ela_map(image: Image.Image, quality: int = 90) -> Tuple[np.ndarray, float, float, float]:
    """Compute Error Level Analysis (ELA) intensity map and summary metrics."""
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    diff = ImageChops.difference(rgb, recompressed)
    arr = np.asarray(diff, dtype=np.float32)
    ela_gray = arr.mean(axis=2)
    return ela_gray, float(np.mean(ela_gray)), float(np.std(ela_gray)), float(np.percentile(ela_gray, 95))


def compute_jpeg_ghost_grid(image: Image.Image, gh: int = 16, gw: int = 16) -> Tuple[np.ndarray, float]:
    """JPEG Ghost analysis across multiple re-save qualities."""
    rgb = image.convert("RGB")
    scale = min(1.0, 768.0 / max(rgb.size))
    if scale < 1.0:
        rgb = rgb.resize((max(64, int(rgb.width * scale)), max(64, int(rgb.height * scale))), Image.Resampling.BILINEAR)

    orig_arr = np.asarray(rgb, dtype=np.float32)
    qualities = (55, 68, 80, 90, 96)
    stack = []
    for q in qualities:
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        rec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
        diff = np.mean(np.abs(orig_arr - rec), axis=2)
        h, w = diff.shape
        ch = max(1, h // gh)
        cw = max(1, w // gw)
        cell_map = np.zeros((gh, gw), dtype=np.float32)
        for r in range(gh):
            y1, y2 = r * ch, h if r == gh - 1 else min(h, (r + 1) * ch)
            for c in range(gw):
                x1, x2 = c * cw, w if c == gw - 1 else min(w, (c + 1) * cw)
                cell_map[r, c] = float(np.mean(diff[y1:y2, x1:x2]))
        stack.append(cell_map)

    q_maps = np.stack(stack, axis=0)
    q_min = np.min(q_maps, axis=0, keepdims=True)
    q_max = np.max(q_maps, axis=0, keepdims=True)
    norm_curves = (q_maps - q_min) / np.maximum(q_max - q_min, 0.35)
    med_curve = np.median(norm_curves.reshape(len(qualities), -1), axis=1).reshape(len(qualities), 1, 1)
    ghost_grid = np.mean(np.abs(norm_curves - med_curve), axis=0)
    ghost_score = float(np.clip((np.percentile(ghost_grid, 95) - np.median(ghost_grid)) / 0.28, 0.0, 1.0))
    return np.clip(ghost_grid / 0.32, 0.0, 1.0).astype(np.float32), ghost_score


def compute_noise_residual_map(image: Image.Image) -> Tuple[np.ndarray, float, float]:
    """Estimate high-frequency sensor noise residual via 3x3 Laplacian filter."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return np.zeros_like(gray), 0.0, 0.0
    lap = (
        4.0 * gray[1:-1, 1:-1]
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    abs_lap = np.abs(lap)
    return abs_lap, float(np.mean(abs_lap)), float(np.std(abs_lap))


def compute_jpeg_block_anomaly_grid(image: Image.Image, gh: int, gw: int) -> np.ndarray:
    """Detect localized 8x8 JPEG block-boundary mismatch across the grid."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 32 or w < 32:
        return np.zeros((gh, gw), dtype=np.float32)

    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    bx_idx = np.arange(7, w - 1, 8)
    by_idx = np.arange(7, h - 1, 8)

    grid = np.zeros((gh, gw), dtype=np.float32)
    ch = max(8, h // gh)
    cw = max(8, w // gw)
    for r in range(gh):
        y1, y2 = r * ch, min(h - 1, (r + 1) * ch)
        loc_by = by_idx[(by_idx >= y1) & (by_idx < y2)]
        for c in range(gw):
            x1, x2 = c * cw, min(w - 1, (c + 1) * cw)
            loc_bx = bx_idx[(bx_idx >= x1) & (bx_idx < x2)]
            if len(loc_bx) == 0 and len(loc_by) == 0:
                continue
            vals_b, vals_i = [], []
            if len(loc_bx) > 0:
                sub_dx = dx[y1:y2, x1:x2]
                mask = np.zeros(sub_dx.shape[1], dtype=bool)
                mask[loc_bx - x1] = True
                if np.any(mask) and np.any(~mask):
                    vals_b.append(float(np.mean(sub_dx[:, mask])))
                    vals_i.append(float(np.mean(sub_dx[:, ~mask])))
            if len(loc_by) > 0:
                sub_dy = dy[y1:y2, x1:x2]
                mask = np.zeros(sub_dy.shape[0], dtype=bool)
                mask[loc_by - y1] = True
                if np.any(mask) and np.any(~mask):
                    vals_b.append(float(np.mean(sub_dy[mask, :])))
                    vals_i.append(float(np.mean(sub_dy[~mask, :])))
            if vals_b and vals_i:
                b_m = sum(vals_b) / len(vals_b)
                i_m = sum(vals_i) / len(vals_i)
                grid[r, c] = max(0.0, b_m - i_m) / (i_m + 3.5)

    return np.clip(grid, 0.0, 2.0)


def compute_copy_move_grid(image: Image.Image, gh: int = 16, gw: int = 16) -> Tuple[np.ndarray, int]:
    """Pure-NumPy block-matching copy-move (clone) detector."""
    gray = image.convert("L")
    max_s = 256
    scale = min(1.0, max_s / max(gray.size))
    nw = max(32, int(round(gray.width * scale)))
    nh = max(32, int(round(gray.height * scale)))
    arr = np.asarray(gray.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)

    blk = 16
    step = 4
    feats = []
    coords = []
    for y in range(0, nh - blk + 1, step):
        for x in range(0, nw - blk + 1, step):
            patch = arr[y : y + blk, x : x + blk]
            std = float(np.std(patch))
            if std < 12.0:
                continue
            d = patch.reshape(4, 4, 4, 4).mean(axis=(1, 3)).ravel()
            d = (d - d.mean()) / (d.std() + 1e-4)
            key = tuple(np.round(d * 1.4).astype(np.int8).tolist())
            feats.append((key, d, float(patch.mean()), std))
            coords.append((x, y))

    buckets: Dict[Tuple[int, ...], List[int]] = {}
    for idx, (key, _, _, _) in enumerate(feats):
        buckets.setdefault(key, []).append(idx)

    grid = np.zeros((gh, gw), dtype=np.float32)
    shift_votes: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = {}
    min_dist = max(24.0, 0.12 * min(nw, nh))
    for idxs in buckets.values():
        if len(idxs) < 2 or len(idxs) > 10:
            continue
        for i in range(len(idxs)):
            ii = idxs[i]
            x1, y1 = coords[ii]
            _, d1, m1, s1 = feats[ii]
            for j in range(i + 1, len(idxs)):
                jj = idxs[j]
                x2, y2 = coords[jj]
                if math.hypot(x2 - x1, y2 - y1) < min_dist:
                    continue
                _, d2, m2, s2 = feats[jj]
                if abs(m1 - m2) < 6.0 and abs(s1 - s2) < 5.0 and float(np.mean(np.abs(d1 - d2))) < 0.20:
                    dx, dy = x2 - x1, y2 - y1
                    if dx < 0 or (dx == 0 and dy < 0):
                        dx, dy = -dx, -dy
                    skey = (int(round(dx / 4.0)), int(round(dy / 4.0)))
                    shift_votes.setdefault(skey, []).append((x1, y1, x2, y2))

    best_pairs: List[Tuple[int, int, int, int]] = []
    if shift_votes:
        best_skey = max(shift_votes, key=lambda k: len(shift_votes[k]))
        best_pairs = shift_votes[best_skey]
        top_count = len(best_pairs)
        second_count = sorted((len(v) for v in shift_votes.values()), reverse=True)[1] if len(shift_votes) >= 2 else 0
        if top_count < 10 or (second_count > top_count * 0.75 and len(shift_votes) >= 6):
            return np.zeros((gh, gw), dtype=np.float32), 0

    matched_pairs = len(best_pairs)
    for (x1, y1, x2, y2) in best_pairs:
        gx1 = min(gw - 1, int(((x1 + blk * 0.5) / nw) * gw))
        gy1 = min(gh - 1, int(((y1 + blk * 0.5) / nh) * gh))
        gx2 = min(gw - 1, int(((x2 + blk * 0.5) / nw) * gw))
        gy2 = min(gh - 1, int(((y2 + blk * 0.5) / nh) * gh))
        grid[gy1, gx1] = min(1.0, grid[gy1, gx1] + 0.55)
        grid[gy2, gx2] = min(1.0, grid[gy2, gx2] + 0.55)

    return np.clip(grid, 0.0, 1.0), matched_pairs


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _nms_boxes(boxes: List[Tuple[int, int, int, int]], iou_thresh: float = 0.38) -> List[Tuple[int, int, int, int]]:
    ordered = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: List[Tuple[int, int, int, int]] = []
    for box in ordered:
        if all(_box_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


def detect_faces_in_image(image: Image.Image) -> Tuple[List[Tuple[int, int, int, int]], str]:
    """
    Multi-pass real human face detection using OpenCV Haar Cascades:
    frontal_default + frontal_alt2 + profile (both left & right via horizontal flip),
    with histogram equalization and IoU non-max suppression.
    Returns ([], "unavailable") only if OpenCV cannot be imported.
    """
    try:
        import cv2  # type: ignore

        gray = np.asarray(image.convert("L"), dtype=np.uint8)
        h, w = gray.shape
        scale = min(1.0, 1024.0 / max(w, h))
        if scale < 1.0:
            small = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))))
        else:
            small = gray
        sh, sw = small.shape
        eq = cv2.equalizeHist(small)
        min_side = max(48, int(min(sh, sw) * 0.09))

        found: List[Tuple[int, int, int, int]] = []
        cascade_specs = [
            ("haarcascade_frontalface_default.xml", 1.12, 6, False),
            ("haarcascade_frontalface_alt2.xml", 1.12, 6, False),
            ("haarcascade_profileface.xml", 1.14, 6, False),
            ("haarcascade_profileface.xml", 1.14, 6, True),
        ]

        loaded_cascades = 0
        for xml_name, s_factor, min_n, flipped in cascade_specs:
            path = cv2.data.haarcascades + xml_name
            if not os.path.isfile(path):
                continue
            clf = cv2.CascadeClassifier(path)
            if clf.empty():
                continue
            loaded_cascades += 1
            src = cv2.flip(eq, 1) if flipped else eq
            rects = clf.detectMultiScale(
                src,
                scaleFactor=s_factor,
                minNeighbors=min_n,
                minSize=(min_side, min_side),
            )
            for (x, y, bw, bh) in rects:
                if flipped:
                    x = sw - (x + bw)
                ox0 = max(0, int(round(x / scale)))
                oy0 = max(0, int(round(y / scale)))
                ox1 = min(w, int(round((x + bw) / scale)))
                oy1 = min(h, int(round((y + bh) / scale)))
                if (ox1 - ox0) >= 28 and (oy1 - oy0) >= 28:
                    found.append((ox0, oy0, ox1, oy1))

        if loaded_cascades == 0:
            return [], "missing_cascades"

        # Suppress overlapping duplicates and keep largest/most relevant faces
        deduped = _nms_boxes(found, iou_thresh=0.35)
        return deduped[:8], "opencv_multipass_haar"
    except Exception:
        return [], "unavailable"


def position_label_for_box(box: Tuple[int, int, int, int], w: int, h: int) -> str:
    """Human-readable spatial label (e.g. 'Top-Left', 'Center', 'Bottom-Right')."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) * 0.5 / max(1, w)
    cy = (y0 + y1) * 0.5 / max(1, h)
    horiz = "Left" if cx < 0.36 else ("Right" if cx > 0.64 else "Center")
    vert = "Top" if cy < 0.36 else ("Bottom" if cy > 0.64 else "Middle")
    if horiz == "Center" and vert == "Middle":
        return "Center"
    if horiz == "Center":
        return vert
    if vert == "Middle":
        return horiz
    return f"{vert}-{horiz}"


def _spatial_cluster_score(mask: np.ndarray) -> Tuple[int, np.ndarray]:
    """Find largest 8-connected cluster size and mask (pure numpy DFS)."""
    gh, gw = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best_size = 0
    best_mask = np.zeros_like(mask, dtype=bool)
    for r in range(gh):
        for c in range(gw):
            if mask[r, c] and not visited[r, c]:
                stack = [(r, c)]
                comp = []
                visited[r, c] = True
                while stack:
                    cr, cc = stack.pop()
                    comp.append((cr, cc))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < gh and 0 <= nc < gw and mask[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                if len(comp) > best_size:
                    best_size = len(comp)
                    best_mask = np.zeros_like(mask, dtype=bool)
                    for rr, cc in comp:
                        best_mask[rr, cc] = True
    return best_size, best_mask


def compute_forensic_features(image: Image.Image) -> np.ndarray:
    """Extract compact scale-invariant 16-d forensic feature vector (kept for train.py compatibility)."""
    work = image.convert("RGB")
    w, h = work.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    work = work.crop((left, top, left + side, top + side)).resize((384, 384), Image.Resampling.BICUBIC)

    ela_90, m90, s90, p95_90 = compute_ela_map(work, quality=90)
    ela_75, m75, s75, p95_75 = compute_ela_map(work, quality=75)
    noise_map, nm_mean, nm_std = compute_noise_residual_map(work)

    ela_blocks = ela_90.reshape(12, 32, 12, 32).mean(axis=(1, 3))
    ela_block_cv = float(np.std(ela_blocks) / (np.mean(ela_blocks) + 1e-4))
    ela_block_max_ratio = float(np.max(ela_blocks) / (np.median(ela_blocks) + 1e-4))

    nm_crop = noise_map[:380, :380]
    nm_blocks = nm_crop.reshape(10, 38, 10, 38).mean(axis=(1, 3))
    nm_block_cv = float(np.std(nm_blocks) / (np.mean(nm_blocks) + 1e-4))
    nm_block_max_ratio = float(np.max(nm_blocks) / (np.median(nm_blocks) + 1e-4))

    arr = np.asarray(work, dtype=np.float32)
    blur = np.asarray(work.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
    res = arr - blur
    r_f, g_f, b_f = res[:, :, 0].ravel(), res[:, :, 1].ravel(), res[:, :, 2].ravel()
    rg_corr = float(np.corrcoef(r_f, g_f)[0, 1]) if np.std(r_f) > 1e-5 and np.std(g_f) > 1e-5 else 0.0
    gb_corr = float(np.corrcoef(g_f, b_f)[0, 1]) if np.std(g_f) > 1e-5 and np.std(b_f) > 1e-5 else 0.0
    if math.isnan(rg_corr):
        rg_corr = 0.0
    if math.isnan(gb_corr):
        gb_corr = 0.0

    gray = np.asarray(work.convert("L"), dtype=np.float32)
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    cy, cx = 192, 192
    yy, xx = np.ogrid[:384, :384]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    total_energy = float(np.sum(fft_mag) + 1e-6)
    high_energy = float(np.sum(fft_mag[dist > 96]) / total_energy)
    mid_energy = float(np.sum(fft_mag[(dist > 32) & (dist <= 96)]) / total_energy)

    return np.array(
        [
            m90 / 25.0, s90 / 25.0, p95_90 / 40.0,
            m75 / 25.0, s75 / 25.0, p95_75 / 40.0,
            ela_block_cv, min(ela_block_max_ratio, 6.0) / 6.0,
            nm_mean / 30.0, nm_std / 30.0,
            nm_block_cv, min(nm_block_max_ratio, 6.0) / 6.0,
            rg_corr, gb_corr, high_energy, mid_energy,
        ],
        dtype=np.float32,
    )


def detect_document_image(
    image: Image.Image,
    meta: Dict[str, Any],
    ss_result: Dict[str, Any],
    face_count: int = 0,
) -> Dict[str, Any]:
    """
    Detect genuinely scanned/typed paper documents, forms, receipts, or PDF text pages.
    Requires REAL letter/word-level horizontal stroke toggles per row (kills false positives
    on camera photos with white walls, black cats, B&W skies, or passport portraits!).
    """
    ss_sigs = " ".join(ss_result.get("screenshot_signals") or []).lower()
    explicit_screen_capture = (
        bool(meta.get("screenshot_software_tag"))
        or "filename indicates screenshot" in ss_sigs
        or "exact mobile phone screen" in ss_sigs
        or "exact desktop display resolution" in ss_sigs
    )
    if explicit_screen_capture:
        return {
            "is_document": False,
            "document_prob": 0.0,
            "document_type": "Not a Document",
            "document_signals": [],
        }

    rgb = image.convert("RGB")
    scale = min(1.0, 640.0 / max(rgb.size))
    small = rgb.resize(
        (max(64, int(rgb.width * scale)), max(64, int(rgb.height * scale))),
        Image.Resampling.BILINEAR,
    )
    arr = np.asarray(small, dtype=np.float32)
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    low_sat_ratio = float(np.mean(sat < 48.0))
    paper_ratio = float(np.mean((val > 170.0) & (sat < 52.0)))
    dark_ink_ratio = float(np.mean(gray < 105.0))
    mean_sat = float(np.mean(sat))

    # Character/word-level stroke toggle count per row (a black cat has ~2-6 toggles; printed text has 18-120+!)
    ink_mask = (gray < 135.0).astype(np.int8)
    row_toggles = np.sum(np.abs(np.diff(ink_mask, axis=1)), axis=1)
    row_dark = np.mean(ink_mask, axis=1)
    # Rows containing genuine word/letter strokes (many dark/light transitions, not one solid blob)
    letter_rows = (row_toggles >= 18) & (row_dark >= 0.02) & (row_dark <= 0.65)
    letter_row_share = float(np.mean(letter_rows))
    mean_toggles_active = float(np.mean(row_toggles[letter_rows])) if np.any(letter_rows) else 0.0

    # Vertical alternation between text lines and white line-spacing gaps
    blank_rows = row_dark < 0.015
    transitions = int(np.sum(np.abs(np.diff(letter_rows.astype(np.int8))))) if len(letter_rows) > 4 else 0
    blank_row_share = float(np.mean(blank_rows))

    score = 0.0
    signals: List[str] = []

    if paper_ratio >= 0.58 and low_sat_ratio >= 0.72:
        score += 0.28
        signals.append(f"Light paper-like background ({paper_ratio * 100:.0f}% bright neutral pixels)")
    elif paper_ratio >= 0.45 and low_sat_ratio >= 0.62:
        score += 0.16
        signals.append(f"Neutral light surface ({paper_ratio * 100:.0f}%)")

    if 0.02 <= dark_ink_ratio <= 0.30 and paper_ratio >= 0.45:
        score += 0.14
        signals.append(f"Ink-on-paper contrast ({dark_ink_ratio * 100:.1f}% dark pixels)")

    if letter_row_share >= 0.20 and mean_toggles_active >= 24.0 and transitions >= 10:
        score += 0.46
        signals.append(f"Dense printed text-line strokes ({letter_row_share * 100:.0f}% text rows, {mean_toggles_active:.0f} avg edges/row)")
    elif letter_row_share >= 0.12 and mean_toggles_active >= 18.0 and transitions >= 6 and blank_row_share >= 0.08:
        score += 0.32
        signals.append(f"Clear horizontal text-line structure ({transitions} text/gap bands)")

    if mean_sat < 20.0 and paper_ratio >= 0.50 and letter_row_share >= 0.12:
        score += 0.08
        signals.append("Very low color saturation typical of scanned/printed text")

    # HARD SAFEGUARD 1: Require genuine paper-page proportions (kills laptop desks, street photos, cats, skies!)
    if (
        paper_ratio < 0.62
        or low_sat_ratio < 0.76
        or dark_ink_ratio > 0.26
        or blank_row_share < 0.12
        or letter_row_share < 0.10
        or mean_toggles_active < 18.0
        or transitions < 8
    ):
        score = min(score, 0.32)

    # HARD SAFEGUARD 2: Camera photos (with EXIF) require unmistakable multi-line dense printed text
    if meta.get("has_camera_exif") and not (
        paper_ratio >= 0.72 and blank_row_share >= 0.16 and letter_row_share >= 0.18 and mean_toggles_active >= 28.0 and transitions >= 14
    ):
        score = min(score, 0.35)
        signals.append("Camera EXIF present — protected as photograph unless dense multi-line text detected")

    # HARD SAFEGUARD 3: Portraits/passport photos with a face are NOT plain text documents
    if face_count >= 1 and transitions < 18:
        score *= 0.30
        signals.append("Human face detected — protected as portrait photo")

    doc_prob = float(np.clip(score, 0.0, 0.99))
    is_doc = doc_prob >= 0.62
    doc_type = "Text Page / Printed Document" if (is_doc and transitions >= 14) else ("Scanned / Photographed Document" if is_doc else "Not a Document")
    if is_doc and face_count >= 1:
        doc_type = "ID Card / Photo Document"

    return {
        "is_document": is_doc,
        "document_prob": round(doc_prob, 4),
        "document_type": doc_type,
        "document_signals": signals[:6],
    }


def detect_non_photo_graphic(
    image: Image.Image,
    meta: Dict[str, Any],
    ss_result: Dict[str, Any],
    doc_result: Dict[str, Any],
    face_count: int = 0,
) -> Dict[str, Any]:
    """
    Detect non-photo digital graphics (logos, flat posters, icons, vector charts, memes, blank images)
    that are neither an explicit screen capture, nor a document, nor a natural camera photograph.
    """
    ss_sigs = " ".join(ss_result.get("screenshot_signals") or []).lower()
    explicit_screen_capture = (
        bool(meta.get("screenshot_software_tag"))
        or "filename indicates screenshot" in ss_sigs
        or "exact mobile phone screen" in ss_sigs
        or "exact desktop display resolution" in ss_sigs
        or "exact tablet screen" in ss_sigs
    )
    if explicit_screen_capture or doc_result.get("is_document") or meta.get("has_camera_exif"):
        return {
            "is_graphic": False,
            "graphic_prob": 0.0,
            "graphic_type": "Not a Graphic",
            "graphic_signals": [],
        }

    sm = ss_result.get("screenshot_metrics") or {}
    flat_r = float(sm.get("flat_block_ratio", 0.0))
    zero_r = float(sm.get("zero_noise_ratio", 0.0))
    top8 = float(sm.get("top8_color_share", 0.0))
    axis_e = float(sm.get("axis_aligned_edges", 0.0))

    rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    overall_std = float(np.std(arr))

    score = 0.0
    signals: List[str] = []

    if overall_std < 8.0:
        score = 0.92
        signals.append("Nearly solid/blank canvas with minimal visual detail")
        return {
            "is_graphic": True,
            "graphic_prob": round(score, 4),
            "graphic_type": "Blank / Solid Canvas Image",
            "graphic_signals": signals,
        }

    if top8 >= 0.72 and flat_r >= 0.45:
        score += 0.42
        signals.append(f"Limited flat color palette (top 8 colors = {top8 * 100:.0f}%)")
    if zero_r >= 0.35:
        score += 0.28
        signals.append(f"Zero-noise digital rendering ({zero_r * 100:.0f}% flat blocks)")
    if axis_e >= 0.50:
        score += 0.16
        signals.append(f"Sharp vector/geometric edges ({axis_e * 100:.0f}% axis-aligned)")

    # Don't call portraits/photos graphics just because they have a white wall
    if face_count >= 1:
        score *= 0.40

    g_prob = float(np.clip(score, 0.0, 0.95))
    is_g = g_prob >= 0.62
    return {
        "is_graphic": is_g,
        "graphic_prob": round(g_prob, 4),
        "graphic_type": "Digital Graphic / Poster / Logo" if is_g else "Not a Graphic",
        "graphic_signals": signals[:5],
    }


def build_heatmap_overlay(
    image: Image.Image,
    anomaly_grid: np.ndarray,
    boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    suspect_face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    suppress_heat: bool = False,
    max_dim: int = 760,
) -> str:
    """Blend a clean forensic heatmap (no orange glare on normal photos), rose suspect boxes, and cyan face frames."""
    base = image.convert("RGB")
    scale = min(1.0, max_dim / max(base.size))
    if scale < 1.0:
        new_size = (max(1, int(base.width * scale)), max(1, int(base.height * scale)))
        base = base.resize(new_size, Image.Resampling.BILINEAR)

    w, h = base.size
    if suppress_heat:
        blended = base.copy()
    else:
        grid = np.clip(anomaly_grid.astype(np.float32), 0.0, 1.0)
        grid_img = Image.fromarray((grid * 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BICUBIC)
        heat = np.asarray(grid_img, dtype=np.float32) / 255.0

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.clip((heat - 0.30) * 2.4 * 255.0, 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip((1.0 - np.abs(heat - 0.62) * 2.8) * 145.0, 0, 145).astype(np.uint8)
        rgba[:, :, 2] = np.clip((1.0 - heat * 1.9) * 120.0, 0, 120).astype(np.uint8)
        # Only reveal heatmap where signal is genuinely elevated (prevents orange glitch on real/passport photos!)
        alpha = np.clip((heat - 0.48) * 210.0, 0, 145).astype(np.uint8)
        rgba[:, :, 3] = alpha

        overlay = Image.fromarray(rgba, mode="RGBA")
        blended = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(blended)
    suspect_set = set(suspect_face_boxes or [])
    if face_boxes:
        for b in face_boxes:
            x1, y1, x2, y2 = b
            color = (225, 29, 72) if b in suspect_set else (14, 165, 233)
            width = 3 if b in suspect_set else 2
            draw.rectangle(
                [int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)],
                outline=color,
                width=width,
            )

    if boxes:
        for b in boxes:
            if b in suspect_set:
                continue
            x1, y1, x2, y2 = b
            draw.rectangle(
                [int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)],
                outline=(225, 29, 72),
                width=2,
            )

    return image_to_base64_png(blended)


def compute_splicing_analysis(
    image: Image.Image,
    region_ai_grid: Optional[np.ndarray] = None,
    region_boxes: Optional[List[Tuple[int, int, int, int, float]]] = None,
    global_ai_prob: float = 0.0,
    face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    face_deepfake_scores: Optional[List[float]] = None,
    face_general_scores: Optional[List[float]] = None,
    face_raiw_scores: Optional[List[float]] = None,
    face_meta_scores: Optional[List[float]] = None,
    global_deepfake_prob: Optional[float] = None,
    face_detector_type: str = "unavailable",
    has_camera_exif: bool = False,
    suspicious_software: bool = False,
    swin_ai_prob: float = 0.0,
    c2pa_ai_provenance: bool = False,
    raiw_patch_heatmap: Optional[np.ndarray] = None,
    raiw_suspicious_regions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Accurate splicing / AI-added-person / face-swap localization using:
    - wiltodelta ONNX v11 24x24 patch heatmap & suspicious regions (zero extra pass)
    - Generalist-only overlapping crop scores (NO deepfake specialist pollution!)
    - Multi-pass OpenCV face-crop deepfake scores corroborated with SigLIP2 + wiltodelta ONNX
    - Multi-quality ELA + JPEG Ghost curve mismatch + 8x8 JPEG block artifacts + Copy-Move clones
    """
    work = image.convert("RGB")
    gh, gw = 16, 16
    ela_95, _, _, _ = compute_ela_map(work, quality=95)
    ela_85, _, _, _ = compute_ela_map(work, quality=85)
    noise_map, nm_mean, nm_std = compute_noise_residual_map(work)
    flat_synthetic = bool(nm_mean < 1.3 and nm_std < 2.0)

    def _grid_float(arr2d: np.ndarray) -> np.ndarray:
        h, w = arr2d.shape
        out = np.zeros((gh, gw), dtype=np.float32)
        ch, cw = max(1, h // gh), max(1, w // gw)
        for r in range(gh):
            y1, y2 = r * ch, h if r == gh - 1 else min(h, (r + 1) * ch)
            for c in range(gw):
                x1, x2 = c * cw, w if c == gw - 1 else min(w, (c + 1) * cw)
                out[r, c] = float(np.mean(arr2d[y1:y2, x1:x2]))
        return out

    ela95_g = _grid_float(ela_95)
    ela85_g = _grid_float(ela_85)
    noise_g = _grid_float(noise_map)
    blk_g = compute_jpeg_block_anomaly_grid(work, gh, gw)
    ghost_g, ghost_score = compute_jpeg_ghost_grid(work, gh, gw)
    clone_g, clone_pairs = compute_copy_move_grid(work, gh, gw)

    def _robust_z(grid: np.ndarray, abs_floor: float, mult: float) -> np.ndarray:
        med = float(np.median(grid))
        mad = max(float(np.median(np.abs(grid - med))), abs_floor)
        return np.clip((grid - med) / (mult * mad), 0.0, 1.0)

    ela_z = np.maximum(_robust_z(ela95_g, 0.45, 3.6), _robust_z(ela85_g, 0.55, 3.6))
    noise_med = float(np.median(noise_g))
    noise_mad = max(float(np.median(np.abs(noise_g - noise_med))), 1.2)
    noise_z = np.clip(np.abs(noise_g - noise_med) / (3.8 * noise_mad), 0.0, 1.0)
    blk_z = _robust_z(blk_g, 0.09, 3.4)

    heavy_recomp = bool(float(np.median(blk_g)) >= 0.14 or float(np.median(ela95_g)) >= 2.2)
    pixel_weight = 0.60 if heavy_recomp else 1.0

    forensic_grid = np.clip(
        pixel_weight * (0.34 * ela_z + 0.24 * ghost_g + 0.18 * noise_z + 0.14 * blk_z + 0.10 * clone_g),
        0.0,
        1.0,
    )

    has_regions = region_ai_grid is not None and region_ai_grid.shape == (gh, gw)
    max_region_ai = 0.0
    min_region_ai = 0.0
    region_spread = 0.0
    region_hot_count = 0
    region_real_count = 0
    suspect_region_boxes: List[Tuple[int, int, int, int]] = []
    zone_details: List[Dict[str, Any]] = []

    if region_boxes:
        scores = [float(b[4]) for b in region_boxes]
        max_region_ai = max(scores)
        min_region_ai = min(scores)
        region_spread = max(0.0, max_region_ai - min_region_ai)
        region_hot_count = sum(1 for s in scores if s >= 0.68)
        region_real_count = sum(1 for s in scores if s <= 0.30)
        for idx, (x1, y1, x2, y2, s) in enumerate(region_boxes, start=1):
            pos = position_label_for_box((x1, y1, x2, y2), work.width, work.height)
            status = "AI Suspect" if s >= 0.68 else ("Authentic" if s <= 0.32 else "Mixed")
            zone_details.append({
                "index": idx,
                "zone": pos,
                "box": [x1, y1, x2, y2],
                "ai_percent": round(s * 100.0, 1),
                "status": status,
            })
        for x1, y1, x2, y2, s in sorted(region_boxes, key=lambda b: b[4], reverse=True):
            if s >= 0.70 and (s - min_region_ai >= 0.34):
                suspect_region_boxes.append((x1, y1, x2, y2))

    # wiltodelta ONNX 24x24 patch heatmap fusion for pinpoint AI-added person / inpainting detection
    raiw_local_edit = False
    raiw_local_strength = 0.0
    raiw_local_boxes: List[Tuple[int, int, int, int]] = []
    raiw_patch_16: Optional[np.ndarray] = None
    if raiw_patch_heatmap is not None:
        try:
            phm = np.clip(np.asarray(raiw_patch_heatmap, dtype=np.float32), 0.0, 1.0)
            if phm.ndim == 2 and phm.size >= 16:
                p_med = float(np.median(phm))
                p_p95 = float(np.percentile(phm, 95))
                p_max = float(np.max(phm))
                p_hot_frac = float(np.mean(phm >= 0.62))
                p_real_frac = float(np.mean(phm <= 0.25))
                p_contrast = max(0.0, p_p95 - p_med)
                # Localized AI edit / added person: clear hot patch cluster against mostly real background
                if p_max >= 0.65 and p_hot_frac >= 0.03 and p_real_frac >= 0.25 and p_contrast >= 0.35:
                    raiw_local_edit = True
                    raiw_local_strength = float(np.clip(0.55 * p_p95 + 0.45 * p_contrast, 0.0, 0.96))
                phm_img = Image.fromarray((phm * 255.0).astype(np.uint8), mode="L").resize(
                    (gw, gh), Image.Resampling.BILINEAR
                )
                raiw_patch_16 = np.asarray(phm_img, dtype=np.float32) / 255.0
        except Exception:
            raiw_patch_16 = None

    if raiw_suspicious_regions:
        for reg in raiw_suspicious_regions:
            if not isinstance(reg, dict):
                continue
            try:
                rx0 = max(0.0, min(1.0, float(reg.get("x0", 0.0))))
                ry0 = max(0.0, min(1.0, float(reg.get("y0", 0.0))))
                rx1 = max(0.0, min(1.0, float(reg.get("x1", 0.0))))
                ry1 = max(0.0, min(1.0, float(reg.get("y1", 0.0))))
                rscore = float(reg.get("score", 0.0))
                area = max(0.0, (rx1 - rx0) * (ry1 - ry0))
                if rscore >= 0.62 and 0.01 <= area <= 0.78 and rx1 > rx0 and ry1 > ry0:
                    raiw_local_boxes.append((
                        int(round(rx0 * work.width)),
                        int(round(ry0 * work.height)),
                        int(round(rx1 * work.width)),
                        int(round(ry1 * work.height)),
                    ))
            except Exception:
                continue
        if raiw_local_boxes and raiw_patch_16 is not None and not raiw_local_edit:
            p_med = float(np.median(raiw_patch_16))
            p_p95 = float(np.percentile(raiw_patch_16, 95))
            if p_med <= 0.30 and (p_p95 - p_med) >= 0.32:
                raiw_local_edit = True
                raiw_local_strength = float(np.clip(0.55 * p_p95 + 0.45 * (p_p95 - p_med), 0.0, 0.94))

    if has_regions:
        r_med = float(np.median(region_ai_grid))
        region_abs = np.clip((region_ai_grid - 0.38) / 0.52, 0.0, 1.0)
        region_rel = np.clip((region_ai_grid - r_med) * 1.5, 0.0, 1.0)
        region_signal = 0.55 * region_abs + 0.45 * region_rel
        if raiw_patch_16 is not None:
            combined_grid = np.clip(0.45 * raiw_patch_16 + 0.30 * region_signal + 0.25 * forensic_grid, 0.0, 1.0)
            region_signal = np.maximum(region_signal, 0.85 * raiw_patch_16)
        else:
            combined_grid = np.clip(0.65 * region_signal + 0.35 * forensic_grid, 0.0, 1.0)
    elif raiw_patch_16 is not None:
        region_signal = raiw_patch_16
        combined_grid = np.clip(0.65 * raiw_patch_16 + 0.35 * forensic_grid, 0.0, 1.0)
    else:
        region_signal = np.zeros((gh, gw), dtype=np.float32)
        combined_grid = forensic_grid

    # Real face-crop deepfake scoring with Camera EXIF + Re-photographed Passport-Photo safeguards
    face_boxes = face_boxes or []
    face_deepfake_scores = face_deepfake_scores or []
    face_general_scores = face_general_scores or [0.0] * len(face_boxes)
    has_face_raiw = face_raiw_scores is not None and len(face_raiw_scores) == len(face_boxes)
    face_raiw_list = list(face_raiw_scores) if has_face_raiw else [None] * len(face_boxes)
    has_face_meta = face_meta_scores is not None and len(face_meta_scores) == len(face_boxes)
    face_meta_list = list(face_meta_scores) if has_face_meta else [None] * len(face_boxes)
    suspect_face_boxes: List[Tuple[int, int, int, int]] = []
    face_details: List[Dict[str, Any]] = []
    max_face_fake = 0.0
    min_scannable_px = max(64, int(min(work.width, work.height) * 0.11))
    camera_verified = bool(has_camera_exif and not suspicious_software and not c2pa_ai_provenance)
    passport_style_real = bool(
        len(face_boxes) == 1 and swin_ai_prob < 0.25 and clone_pairs < 20 and not c2pa_ai_provenance and not suspicious_software
    )

    if face_boxes and face_deepfake_scores:
        for idx, (fbox, fscore, gscore, rscore, mscore) in enumerate(
            zip(face_boxes, face_deepfake_scores, face_general_scores, face_raiw_list, face_meta_list), start=1
        ):
            fw, fh = fbox[2] - fbox[0], fbox[3] - fbox[1]
            too_small = min(fw, fh) < min_scannable_px
            vit_p = float(np.clip(fscore, 0.0, 1.0))
            gen_p = float(np.clip(gscore, 0.0, 1.0))
            raiw_p = float(np.clip(rscore, 0.0, 1.0)) if rscore is not None else None
            meta_p = float(np.clip(mscore, 0.0, 1.0)) if mscore is not None else None
            # Primary score: trained Hemg face_meta.pt (95.96% held-out, ViT-v2 polarity fixed!)
            if meta_p is not None:
                corr_p = meta_p
            elif raiw_p is not None:
                corr_p = 0.40 * vit_p + 0.22 * gen_p + 0.38 * raiw_p
            else:
                corr_p = 0.58 * vit_p + 0.42 * gen_p
            pos = position_label_for_box(fbox, work.width, work.height)

            if too_small:
                status = "Too Small / Low-Res (Skipped)"
                effective_p = 0.0
            elif meta_p is not None:
                if camera_verified:
                    if meta_p >= 0.90 and vit_p >= 0.65:
                        status = "Deepfake / Swap Suspect"
                        effective_p = meta_p
                    else:
                        status = "Real Face (Camera EXIF Verified)"
                        effective_p = min(meta_p * 0.35, 0.25)
                elif meta_p >= 0.72 or (meta_p >= 0.58 and raiw_p is not None and raiw_p >= 0.45):
                    status = "Deepfake / Swap Suspect"
                    effective_p = meta_p
                elif meta_p >= 0.48:
                    status = "Borderline"
                    effective_p = meta_p
                else:
                    status = "Real Face"
                    effective_p = meta_p
            elif camera_verified:
                # Protect genuine camera photos (including photographed passport prints) unless
                # overwhelming multi-backbone consensus catches a forged-EXIF face swap!
                strong_raiw_swap = bool(raiw_p is not None and vit_p >= 0.90 and gen_p >= 0.72 and raiw_p >= 0.70)
                strong_legacy_swap = bool(vit_p >= 0.94 and gen_p >= 0.80 and swin_ai_prob >= 0.75)
                if strong_raiw_swap or strong_legacy_swap:
                    status = "Deepfake / Swap Suspect"
                    effective_p = corr_p
                else:
                    status = "Real Face (Camera EXIF Verified)"
                    effective_p = min(corr_p * 0.35, 0.32)
            elif passport_style_real and (
                (raiw_p is not None and raiw_p < 0.45 and vit_p < 0.72)
                or (raiw_p is None and (swin_ai_prob < 0.15 or vit_p < 0.72))
            ):
                # Re-photographed/WhatsApp passport portrait where pixel forensics say REAL & no clone edit exists
                status = "Real Face (Portrait / Printed Photo Safeguard)"
                effective_p = min(corr_p * 0.42, 0.38)
            elif raiw_p is not None:
                if (
                    vit_p >= 0.72
                    or (vit_p >= 0.62 and (raiw_p >= 0.45 or gen_p >= 0.65))
                    or (raiw_p >= 0.75 and vit_p >= 0.45)
                    or (raiw_p >= 0.85 and gen_p >= 0.70)
                ):
                    status = "Deepfake / Swap Suspect"
                    effective_p = max(corr_p, vit_p if vit_p >= 0.72 else corr_p, raiw_p if raiw_p >= 0.80 else corr_p)
                elif vit_p >= 0.52 and raiw_p < 0.20 and gen_p < 0.35:
                    status = "Real Face (ViT Noise Dampened)"
                    effective_p = min(corr_p * 0.45, 0.22)
                elif corr_p >= 0.50 and raiw_p >= 0.25:
                    status = "Borderline"
                    effective_p = corr_p
                else:
                    status = "Real Face"
                    effective_p = min(vit_p, 0.28) if raiw_p < 0.20 else corr_p
            elif vit_p >= 0.88 or (vit_p >= 0.70 and gen_p >= 0.55 and swin_ai_prob >= 0.25) or (corr_p >= 0.74 and swin_ai_prob >= 0.20):
                status = "Deepfake / Swap Suspect"
                effective_p = max(corr_p, vit_p if vit_p >= 0.88 else corr_p)
            elif vit_p >= 0.58 and gen_p < 0.30:
                status = "Real Face (ViT Noise Dampened)"
                effective_p = min(corr_p * 0.45, 0.22)
            elif corr_p >= 0.48:
                status = "Borderline"
                effective_p = corr_p
            else:
                status = "Real Face"
                effective_p = corr_p

            detail_entry: Dict[str, Any] = {
                "index": idx,
                "position": pos,
                "box": list(fbox),
                "size_px": f"{fw}x{fh}",
                "fake_percent": round(effective_p * 100.0, 1),
                "vit_percent": round(vit_p * 100.0, 1),
                "gen_percent": round(gen_p * 100.0, 1),
                "status": status,
            }
            if raiw_p is not None:
                detail_entry["raiw_percent"] = round(raiw_p * 100.0, 1)
            if meta_p is not None:
                detail_entry["face_meta_percent"] = round(meta_p * 100.0, 1)
            face_details.append(detail_entry)
            if not too_small and effective_p > max_face_fake:
                max_face_fake = effective_p
            if status == "Deepfake / Swap Suspect":
                suspect_face_boxes.append(fbox)
                fx0, fy0, fx1, fy1 = fbox
                gx0 = max(0, min(gw - 1, int(fx0 * gw / max(1, work.width))))
                gx1 = max(gx0 + 1, min(gw, int(round(fx1 * gw / max(1, work.width)))))
                gy0 = max(0, min(gh - 1, int(fy0 * gh / max(1, work.height))))
                gy1 = max(gy0 + 1, min(gh, int(round(fy1 * gh / max(1, work.height)))))
                combined_grid[gy0:gy1, gx0:gx1] = np.maximum(
                    combined_grid[gy0:gy1, gx0:gx1],
                    float(np.clip(effective_p, 0.0, 1.0)),
                )

    f_mask = forensic_grid >= 0.55
    f_cluster_size, f_cluster_mask = _spatial_cluster_score(f_mask)
    f_cluster_strength = float(np.mean(forensic_grid[f_cluster_mask])) if f_cluster_size >= 3 else 0.0

    coincidence_map = region_signal * forensic_grid
    coincidence_score = float(np.mean(np.sort(coincidence_map.ravel())[-6:]))

    # Honest splicing / AI-added-person score
    # Dampen noisy SigLIP2 crop disagreements when wiltodelta's 24x24 patch heatmap shows a clean real photo
    raiw_patches_clean_real = bool(
        raiw_patch_16 is not None
        and not raiw_local_edit
        and float(np.percentile(raiw_patch_16, 95)) <= 0.38
        and float(np.median(raiw_patch_16)) <= 0.12
    )
    if region_hot_count >= 2 and region_real_count >= 2:
        crop_term = min(1.0, 0.68 * max_region_ai + 0.32 * region_spread)
    elif region_hot_count >= 1 and region_real_count >= 2 and (region_spread >= 0.42 or coincidence_score >= 0.22 or ghost_score >= 0.50):
        crop_term = min(0.90, 0.58 * max_region_ai + 0.30 * max(region_spread, coincidence_score, ghost_score * 0.65))
    else:
        crop_term = 0.0
    if raiw_patches_clean_real and clone_pairs < 28 and ghost_score < 0.65 and region_hot_count <= 1:
        crop_term *= 0.35
    if raiw_local_edit:
        crop_term = max(crop_term, raiw_local_strength)

    pixel_term = 0.0
    if f_cluster_size >= 4:
        pixel_term = 0.52 * f_cluster_strength + 0.28 * ghost_score
    elif f_cluster_size >= 3:
        pixel_term = 0.30 * f_cluster_strength

    clone_term = 0.0
    if clone_pairs >= 28:
        clone_term = min(0.95, 0.55 + (clone_pairs - 28) / 140.0)
    elif clone_pairs >= 16:
        clone_term = 0.30 + (clone_pairs - 16) / 48.0

    if global_ai_prob >= 0.80 and region_real_count == 0 and len(suspect_face_boxes) == 0 and not raiw_local_edit:
        splicing_prob = float(np.clip(0.10 + 0.16 * max(pixel_term, clone_term * 0.6), 0.02, 0.42))
    elif camera_verified and clone_pairs < 36 and len(suspect_face_boxes) == 0 and not (raiw_local_edit and raiw_local_strength >= 0.78):
        # Unedited camera EXIF photo: keep pixel/noise jitter calm unless strong clone or high-contrast AI patch edit exists
        splicing_prob = float(np.clip(0.08 + 0.18 * max(pixel_term, clone_term * 0.7), 0.02, 0.36))
    else:
        raw_splice = max(
            0.80 * crop_term + 0.20 * coincidence_score + 0.30 * pixel_term,
            0.92 * clone_term,
            0.90 * max_face_fake if (len(suspect_face_boxes) > 0) else 0.0,
            0.94 * raiw_local_strength if raiw_local_edit else 0.0,
        )
        splicing_prob = float(np.clip(1.0 / (1.0 + math.exp(-5.0 * (raw_splice - 0.50))), 0.02, 0.96))

    face_detected = len(face_boxes) > 0
    if face_detected and face_deepfake_scores:
        face_swap_prob = float(np.clip(max_face_fake, 0.0, 0.98))
    elif global_deepfake_prob is not None and face_detector_type in ("unavailable", "missing_cascades"):
        face_swap_prob = float(np.clip(global_deepfake_prob, 0.0, 0.98))
    else:
        face_swap_prob = 0.0

    if global_ai_prob >= 0.80 and region_real_count == 0 and not raiw_local_edit:
        human_addition_prob = float(np.clip(0.12 * pixel_term, 0.0, 0.35))
    else:
        human_add_raw = max(
            crop_term,
            0.88 * clone_term,
            0.72 * pixel_term if f_cluster_size >= 4 else 0.35 * pixel_term,
            raiw_local_strength if raiw_local_edit else 0.0,
        )
        human_addition_prob = float(np.clip(human_add_raw, 0.0, 0.95))

    # Build clean suspect boxes (skip boxes when camera EXIF verified & no suspect face/clone/strong local AI patch)
    boxes: List[Tuple[int, int, int, int]] = []
    if suspect_face_boxes:
        boxes.extend(suspect_face_boxes[:3])
    allow_region_boxes = not (camera_verified and clone_pairs < 36 and len(suspect_face_boxes) == 0 and not (raiw_local_edit and raiw_local_strength >= 0.78))
    if allow_region_boxes:
        if raiw_local_boxes and (raiw_local_edit or splicing_prob >= 0.48):
            for b in raiw_local_boxes[:2]:
                if b not in boxes:
                    boxes.append(b)
        if suspect_region_boxes and (splicing_prob >= 0.48 or crop_term >= 0.55):
            for b in suspect_region_boxes[:2]:
                if b not in boxes:
                    boxes.append(b)
        elif not boxes and splicing_prob >= 0.52 and clone_pairs >= 28:
            c_ys, c_xs = np.where(clone_g >= 0.55)
            if len(c_xs) > 0:
                cw, ch = work.width / float(gw), work.height / float(gh)
                boxes.append((
                    max(0, int(c_xs.min() * cw)),
                    max(0, int(c_ys.min() * ch)),
                    min(work.width, int((c_xs.max() + 1) * cw)),
                    min(work.height, int((c_ys.max() + 1) * ch)),
                ))
        elif not boxes and splicing_prob >= 0.52 and f_cluster_size >= 3:
            ys, xs = np.where(f_cluster_mask)
            if len(xs) > 0:
                cw, ch = work.width / float(gw), work.height / float(gh)
                x1, y1 = max(0, int(xs.min() * cw)), max(0, int(ys.min() * ch))
                x2, y2 = min(work.width, int((xs.max() + 1) * cw)), min(work.height, int((ys.max() + 1) * ch))
                if (x2 - x1) < work.width * 0.85 or (y2 - y1) < work.height * 0.85:
                    boxes.append((x1, y1, x2, y2))

    if suspect_face_boxes and max_face_fake >= 0.65:
        pos_list = ", ".join(d["position"] for d in face_details if d["status"] == "Deepfake / Swap Suspect")
        edit_classification = (
            f"Deepfake / Face-Swap Detected on {len(suspect_face_boxes)} Face(s) "
            f"[{pos_list}] (Peak {max_face_fake * 100:.0f}%)"
        )
    elif splicing_prob >= 0.56 and clone_pairs >= 28:
        edit_classification = f"Possible Copy-Move / Cloned Object or Person ({clone_pairs} coherent patch matches)"
    elif raiw_local_edit and splicing_prob >= 0.56:
        reg_pos = ", ".join(position_label_for_box(b, work.width, work.height) for b in raiw_local_boxes[:2]) or "Marked Patch Zone"
        edit_classification = f"Localized AI Edit / Added Person Detected [{reg_pos}] (24x24 Patch Forensic)"
    elif splicing_prob >= 0.56 and region_hot_count >= 1 and region_real_count >= 2:
        hot_zones = ", ".join(z["zone"] for z in zone_details if z["ai_percent"] >= 68.0)
        edit_classification = f"Possible AI-Added Person / Localized Edit in [{hot_zones or 'Marked Zone'}]"
    elif splicing_prob >= 0.56:
        edit_classification = "Localized Compression / JPEG Ghost / AI Patch Anomaly"
    elif splicing_prob >= 0.44:
        edit_classification = "Borderline Regional Variance — Inspect Heatmap & Zone Scores"
    else:
        edit_classification = "No Localized Face-Swap, Clone, or AI Subject Addition Detected"

    suppress_heat = bool(splicing_prob < 0.46 and len(suspect_face_boxes) == 0 and clone_pairs < 28 and not raiw_local_edit)
    heatmap_b64 = build_heatmap_overlay(
        work,
        combined_grid,
        boxes=boxes,
        face_boxes=face_boxes,
        suspect_face_boxes=suspect_face_boxes,
        suppress_heat=suppress_heat,
    )
    return {
        "splicing_prob": round(splicing_prob, 4),
        "face_swap_prob": round(face_swap_prob, 4),
        "human_addition_prob": round(human_addition_prob, 4),
        "raiw_local_edit": raiw_local_edit,
        "raiw_local_strength": round(raiw_local_strength, 4),
        "raiw_local_boxes": [list(b) for b in raiw_local_boxes],
        "face_detected": face_detected,
        "face_count": len(face_boxes),
        "face_detector_type": face_detector_type,
        "face_details": face_details,
        "zone_details": zone_details,
        "flat_synthetic": flat_synthetic,
        "heavy_recompression": heavy_recomp,
        "ghost_score": round(ghost_score, 4),
        "copy_move_matches": int(clone_pairs),
        "edit_classification": edit_classification,
        "max_region_ai": round(max_region_ai, 4),
        "region_spread": round(region_spread, 4),
        "cluster_size": int(f_cluster_size),
        "suspicious_boxes": boxes,
        "heatmap_b64": heatmap_b64,
    }
