# Build recipe, not the original VM image. See README for validation limits.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY repro/real-backend-seed7/artifacts/packages.txt /tmp/constraints.txt
# The CUDA runtime libraries are supplied by the pinned PyTorch pip dependencies.
RUN pip install --no-cache-dir -c /tmp/constraints.txt \
    vllm==0.8.5 torch==2.6.0 transformers==4.51.3 huggingface-hub==0.30.2 \
    numpy==1.26.4 gymnasium==1.4.0 aiohttp==3.14.5
COPY pyproject.toml ./
COPY src ./src
COPY experiments ./experiments
COPY repro/real-backend-seed7 ./repro/real-backend-seed7
ENV PYTHONPATH=/workspace/src:/workspace \
    PYTHONUNBUFFERED=1 VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 DO_NOT_TRACK=1
CMD ["python", "repro/real-backend-seed7/verify.py"]
