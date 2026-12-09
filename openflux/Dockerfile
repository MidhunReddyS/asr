FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch wheels bundle their own CUDA runtime; only the host driver is needed.
#   cu128 (default): Volta..Blackwell (RTX 50xx needs this).  cu126: also supports older Pascal GPUs.
ARG TORCH_CUDA=cu128
ARG TORCH_VERSION=2.8.0
RUN pip install --upgrade pip \
    && pip install "torch==${TORCH_VERSION}" torchaudio=="${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/${TORCH_CUDA}

COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends g++ git \
    && pip install Cython packaging && pip install -r requirements.txt \
    && apt-get purge -y --auto-remove g++ git && rm -rf /var/lib/apt/lists/*

# Turn detection: Silero VAD + Smart Turn (ONNX on CPU). silero-vad without its deps: torch is already here.
RUN pip install "onnxruntime>=1.18" && pip install --no-deps "silero-vad==6.3"

# Models are NOT baked in: they are downloaded into the /models volume on first start (Phase 0).
COPY openflux/ ./openflux/
COPY scripts/ ./scripts/
COPY tools/ ./tools/
COPY client/ ./client/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "openflux.app:app", "--host", "0.0.0.0", "--port", "8000", "--ws-ping-interval", "20"]
