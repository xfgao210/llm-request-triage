#!/bin/bash
# CPU-only preflight: prepare a boot disk before paying for a GPU.
set -euo pipefail
mkdir -p /opt/triage
trap 'touch /opt/triage/preflight.failed' ERR
exec > >(tee -a /opt/triage/preflight.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get -o Dpkg::Lock::Timeout=300 install -y \
  python3-venv nvidia-driver-580-server "linux-modules-nvidia-580-server-$(uname -r)"
# Remove any competing open-module package from this disposable image.
python3 - <<'PY'
import subprocess
p = subprocess.run(['dpkg-query', '-W', '-f=${binary:Package} ${Status}\n',
                    '*nvidia*open*'], capture_output=True, text=True)
packages = [l.split()[0] for l in p.stdout.splitlines()
            if l.endswith('install ok installed')]
if packages:
    subprocess.run(['apt-get', 'remove', '-y', *packages], check=True)
PY
depmod -a
test "$(modinfo -F license nvidia)" = NVIDIA
/usr/bin/python3 -m venv /opt/triage/v100-venv
constraints=()
if curl -fsS --max-time 10 -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/triage-constraints \
  -o /opt/triage/constraints.txt.part; then
  mv /opt/triage/constraints.txt.part /opt/triage/constraints.txt
  constraints=(-c /opt/triage/constraints.txt)
fi
/opt/triage/v100-venv/bin/pip install --disable-pip-version-check \
  "${constraints[@]}" \
  'vllm==0.8.5' 'transformers==4.51.3' 'huggingface-hub==0.30.2' 'numpy==1.26.4' 'gymnasium>=0.29,<2'
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
/opt/triage/v100-venv/bin/python - <<'PY'
import torch
from huggingface_hub import snapshot_download
import vllm, gymnasium
print('Prepared torch:', torch.__version__, torch.version.cuda, flush=True)
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',
                  revision='7ae557604adf67be50417f59c2c2f167def9a775',
                  allow_patterns=['*.json', '*.safetensors', '*.txt', 'LICENSE'])
PY
touch /opt/triage/preflight.ready
echo PREFLIGHT_READY
