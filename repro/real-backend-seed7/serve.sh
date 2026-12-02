#!/bin/bash
set -euo pipefail
python - <<'PY'
import torch
from huggingface_hub import snapshot_download
assert torch.cuda.is_available(), 'GPU unavailable; check NVIDIA Container Toolkit'
assert torch.__version__.split('+')[0] == '2.6.0', torch.__version__
assert torch.version.cuda == '12.4', torch.version.cuda
assert 'V100' in torch.cuda.get_device_name(0), 'This reproduction profile requires a V100'
torch.ones(1, device='cuda').sum().item()
print('GPU:', torch.cuda.get_device_name(0), flush=True)
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',
    revision='7ae557604adf67be50417f59c2c2f167def9a775',
    allow_patterns=['*.json', '*.safetensors', '*.txt', 'LICENSE'])
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --tokenizer-revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --disable-log-requests --uvicorn-log-level warning \
  --host 0.0.0.0 --port 8000 --dtype half --max-model-len 24576 \
  --no-enable-chunked-prefill --max-num-batched-tokens 24576 \
  --max-num-seqs 32 --gpu-memory-utilization 0.70 --enforce-eager
