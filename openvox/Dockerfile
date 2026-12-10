FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# GPU (default): swap the CPU onnxruntime for onnxruntime-gpu with CUDA 12 + cuDNN 9 as pip packages
# (only the host's NVIDIA driver is needed). ORT=cpu keeps the CPU build: a smaller image for CPU hosts.
ARG ORT=gpu
RUN if [ "$ORT" = "gpu" ]; then \
      pip uninstall -y onnxruntime && pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"; \
    fi

# Models are NOT baked in: Kokoro (~330 MB) is downloaded into the /models volume on first start.
COPY openvox/ ./openvox/
COPY scripts/ ./scripts/
COPY tools/ ./tools/
COPY client/ ./client/

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD curl -fs http://localhost:8001/health || exit 1
# Graceful shutdown on SIGTERM (drains live sessions; openvox/serve.py), JSON logs, keys.
CMD ["python", "-m", "openvox.serve"]
