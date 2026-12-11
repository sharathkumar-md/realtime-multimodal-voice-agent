# Real-time multimodal voice agent: GPU image (NVIDIA driver + NVIDIA Container Toolkit on the host;
# on Windows: Docker Desktop with the WSL2 backend). Models download on first start into the /models volume.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    HF_HUB_DISABLE_PROGRESS_BARS=1

# espeak-ng: Kokoro's out-of-vocabulary G2P fallback; libsndfile1: soundfile; curl: healthcheck + spaCy model
RUN apt-get update \
 && apt-get install -y --no-install-recommends espeak-ng libsndfile1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CUDA 12.8 build of torch; its nvidia-* wheels also provide cuBLAS/cuDNN for CTranslate2 (faster-whisper)
RUN pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements.lock.txt .
RUN pip install -r requirements.lock.txt \
 && curl -fsSL -o /tmp/en_core_web_sm-3.7.1-py3-none-any.whl \
      https://huggingface.co/spacy/en_core_web_sm/resolve/main/en_core_web_sm-any-py3-none-any.whl \
 && pip install /tmp/en_core_web_sm-3.7.1-py3-none-any.whl \
 && rm /tmp/*.whl

ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

COPY agent ./agent
COPY client ./client
COPY bench ./bench
COPY tests ./tests

ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=180s \
  CMD curl -fs http://127.0.0.1:8000/health || exit 1
CMD ["python", "-m", "agent.main"]
