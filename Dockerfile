# AdaFace IR101 inference handler — GPU (CUDA 11.8 + cuDNN 8)
# Build: docker build -t <user>/insightface-runpod:latest .
# Push:  docker push <user>/insightface-runpod:latest
#
# To use a RunPod Network Volume for persistent model storage:
#   1. Create a volume and mount it at /runpod-volume in the RunPod console
#   2. Set env var INSIGHTFACE_HOME=/runpod-volume
#   Models download once to the volume; cold start drops from ~90s to ~5s.

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# Python 3.10 + build tools (insightface compiles a Cython extension) + OpenCV runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-dev \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# onnxruntime-gpu 1.18.0 targets CUDA 11.x / 12.x + cuDNN 8.
# Do NOT use 1.24.4 — that is the CPU-only package listed in the main requirements.txt.
RUN pip3 install --no-cache-dir \
    onnxruntime-gpu==1.18.0 \
    insightface==0.7.3 \
    opencv-python-headless==4.9.0.80 \
    runpod==1.7.0 \
    gdown==6.1.0 \
    requests==2.33.1 \
    numpy==1.26.4

WORKDIR /app
COPY handler.py download_models.py ./

# download_models.py is idempotent — skips files already on the network volume.
CMD ["sh", "-c", "python -u download_models.py && python -u handler.py"]
