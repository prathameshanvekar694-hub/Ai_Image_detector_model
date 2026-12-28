---
title: Detector AI
emoji: 🔎
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Detector AI — Multi-Model Image Forensics Workbench

Full-stack static image forensic workbench (`FastAPI` + `HTML/CSS/JS`) with **zero accuracy compromise**:

- **wiltodelta ONNX v11** (`wiltodelta/raiw-source-classify`) — 24×24 patch heatmap & 10-provider attribution
- **SigLIP2** (`Ateeqq/ai-vs-human-image-detector`)
- **SDXL Swin** (`Organika/sdxl-detector`)
- **Deepfake ViT v2** (`prithivMLmods/Deep-Fake-Detector-v2-Model`, inverted `id2label` fixed via `ai_idx_override: 0`)
- **Deepfake ViT Exp-02-21** (`prithivMLmods/Deepfake-Detection-Exp-02-21`)
- **CLIP Category Router** (`openai/clip-vit-base-patch32`)
- **Calibrated Fusion Meta-Classifier** (`backend/fusion_meta.pt`)
- **Cryptographic C2PA** (`c2pa-python`) + **Visible Gemini 4-point Sparkle Logo Detector** + **Ghost / Copy-Move / FFT**

## Automatic GitHub → Hugging Face Spaces Deploy

Add these repository secrets on GitHub (`Settings → Secrets and variables → Actions`):

- `HF_TOKEN` — Hugging Face Access Token with **Write** permission
- `HF_USERNAME` — your Hugging Face username
- `HF_SPACE_NAME` — your Space name (e.g., `detector-ai`)

Every push to `main` automatically deploys to `https://<HF_USERNAME>-<HF_SPACE_NAME>.hf.space` (free `cpu-basic`: 2 vCPU, 16 GB RAM, 50 GB disk).
