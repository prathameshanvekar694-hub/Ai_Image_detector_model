FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    AVISHAKAR_OFFLINE=0

# Runtime libs for OpenCV headless + ONNX/PyTorch OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces (also safe for Render/Railway/Cloud Run)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install CPU-only PyTorch first to avoid large CUDA wheels
# Verified on download.pytorch.org/whl/cpu: torch-2.15.0+cpu & torchvision-0.29.1+cpu exist for Linux cp312
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0 torchvision==0.29.1

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy only runtime backend and frontend files (no datasets/training scripts/venv)
COPY --chown=appuser:appuser backend/app.py backend/forensics.py backend/category_clip.py backend/fusion_meta.pt /app/backend/
COPY --chown=appuser:appuser frontend/ /app/frontend/

RUN mkdir -p /home/appuser/.cache/huggingface && chown -R appuser:appuser /home/appuser/.cache
USER appuser
ENV HF_HOME=/home/appuser/.cache/huggingface

EXPOSE 7860
WORKDIR /app/backend
CMD ["python", "app.py"]
