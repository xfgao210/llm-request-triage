#!/bin/bash
# V100 fallback profile. Run as root on a disposable experiment VM.
# The provisioning command must separately enforce the cloud runtime limit.
set -euo pipefail
if [ "$(id -u)" != 0 ]; then
  echo "Run this experiment startup script as root" >&2
  exit 2
fi
mkdir -p /opt/triage
exec > >(tee -a /opt/triage/v100-setup.log) 2>&1

if ! nvidia-smi; then
  # Volta needs the proprietary module. The current DLVM image may contain
  # the open module, which cannot initialize V100 (no GSP).
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get -o Dpkg::Lock::Timeout=300 install -y \
    nvidia-driver-580-server "linux-modules-nvidia-580-server-$(uname -r)"
  modprobe -r nvidia_drm nvidia_modeset nvidia_uvm nvidia || true
  depmod -a
  modprobe nvidia
fi
nvidia-smi
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader)
case "$gpu_name" in
  *V100*) ;;
  *) echo "This profile requires one V100; found: $gpu_name" >&2; exit 2 ;;
esac

# Keep Volta on the V0 engine and CUDA 12.4 wheels (torch 2.6.0).
# Isolate this environment from the DLVM image's CUDA 12.9/PyTorch stack.
if [ ! -x /opt/triage/v100-venv/bin/pip ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get -o Dpkg::Lock::Timeout=300 install -y python3-venv
  /usr/bin/python3 -m venv /opt/triage/v100-venv
fi
constraints=()
if [ -s /opt/triage/constraints.txt ]; then
  constraints=(-c /opt/triage/constraints.txt)
fi
/opt/triage/v100-venv/bin/pip install --disable-pip-version-check "${constraints[@]}" \
  'vllm==0.8.5' 'transformers==4.51.3' 'huggingface-hub==0.30.2' 'numpy==1.26.4'
/opt/triage/v100-venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'No CUDA device; do not fall back to CPU'
torch.ones(1, device='cuda').sum().item()
print('Validated CUDA kernel:', torch.__version__, torch.version.cuda,
      torch.cuda.get_device_name(0), flush=True)
PY
/opt/triage/v100-venv/bin/pip freeze > /opt/triage/v100-packages.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
exec /opt/triage/v100-venv/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --disable-log-requests --uvicorn-log-level warning \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --tokenizer-revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --host 127.0.0.1 --port 8000 --dtype half --max-model-len 24576 --no-enable-chunked-prefill --max-num-batched-tokens 24576 \
  --max-num-seqs 32 --gpu-memory-utilization 0.70 --enforce-eager
