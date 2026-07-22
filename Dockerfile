FROM python:3.12-slim

# Set environment variables for non-interactive installs and unbuffered Python
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Install persistent runtime dependencies (libsndfile for audio, ffmpeg for media processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements file first for caching
COPY requirements.txt .

# Install build dependencies, build PyTorch/NeMo, preload model, and purge build tools in a single layer to minimize image size
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    git \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir Cython packaging \
    && pip install --no-cache-dir "torch>=2.7.0" --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir -r requirements.txt \
    && python -c "import nemo.collections.asr as nemo_asr; nemo_asr.models.ASRModel.from_pretrained('nvidia/parakeet_realtime_eou_120m-v1')" \
    && apt-get purge -y --auto-remove g++ git \
    && rm -rf /var/lib/apt/lists/*

# Copy application files
COPY client/ ./client/
COPY asr_service.py .
COPY nemo_utils.py .
COPY server.py .

EXPOSE 8000

CMD ["python", "server.py"]
