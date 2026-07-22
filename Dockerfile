FROM python:3.12-slim

# Install system dependencies (libsndfile for audio, g++ and git for building nemo)
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    git \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install packaging tools
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir Cython packaging

# Pre-install PyTorch with CUDA 12.4 support (compatible with host's 12.9 driver)
RUN pip install --no-cache-dir "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cu124

# Copy requirements and install dependencies (including nemo_toolkit and nvidia-pipecat)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY client/ ./client/
COPY asr_service.py .
COPY nemo_utils.py .
COPY server.py .

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

CMD ["python", "server.py"]
