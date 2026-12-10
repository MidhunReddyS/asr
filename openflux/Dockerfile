FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg curl gcc libc6-dev \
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
# Pipecat's Silero model (a 5.x build) decides only when speech starts: OPENFLUX_START_VAD_MODEL.
# Taken from the pipecat-ai wheel (BSD-2; the model is Silero's, MIT); its md5 is checked.
RUN pip download -q --no-deps "pipecat-ai==1.14.0" -d /tmp/pc \
    && mkdir -p /opt/silero \
    && python -c "import glob, hashlib, zipfile; \
d = zipfile.ZipFile(glob.glob('/tmp/pc/*.whl')[0]).read('pipecat/audio/vad/data/silero_vad.onnx'); \
assert hashlib.md5(d).hexdigest() == '302cb198a7bb0400c62b73db2942737f'; \
open('/opt/silero/silero_vad_v5.onnx', 'wb').write(d)" \
    && rm -rf /tmp/pc

# Models are NOT baked in: they are downloaded into the /models volume on first start (Phase 0).
COPY openflux/ ./openflux/
COPY scripts/ ./scripts/
COPY tools/ ./tools/
COPY client/ ./client/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD curl -fs http://localhost:8000/health || exit 1
# Graceful shutdown on SIGTERM (drains live sessions; openflux/serve.py), JSON logs, keys, timeouts.
CMD ["python", "-m", "openflux.serve"]
