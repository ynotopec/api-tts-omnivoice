FROM nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    VENV_DIR=/opt/venv \
    UV_NO_CACHE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates build-essential python3.12 python3.12-venv \
    python3.12-dev ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
WORKDIR /app
ARG VLLM_VERSION=0.19.0
ARG VLLM_OMNI_GIT_REF=v0.19.0rc1
ARG VLLM_CUDA_TAG=cu130
COPY install.sh ./
RUN bash ./install.sh

COPY run.sh omnivoice.yaml ./
EXPOSE 8091
CMD ["bash", "/app/run.sh", "0.0.0.0", "8091"]
