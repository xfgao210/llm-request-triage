#!/bin/bash
# Disposable single-GPU presentation host. Provision with a cloud deletion deadline.
set -euo pipefail
mkdir -p /opt/triage
exec > >(tee -a /opt/triage/setup.log) 2>&1
trap 'touch /opt/triage/setup.failed' ERR
export DEBIAN_FRONTEND=noninteractive
export HF_HOME=/opt/triage/cache HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
apt-get update
apt-get -o Dpkg::Lock::Timeout=300 install -y python3-venv curl
if ! nvidia-smi; then
  apt-get -o Dpkg::Lock::Timeout=300 install -y nvidia-driver-580-server "linux-modules-nvidia-580-server-$(uname -r)"
  /usr/bin/python3 - <<'PY'
import subprocess
p=subprocess.run(['dpkg-query','-W','-f=${binary:Package} ${Status}\n','*nvidia*open*'],capture_output=True,text=True)
packages=[line.split()[0] for line in p.stdout.splitlines() if line.endswith('install ok installed')]
if packages:subprocess.run(['apt-get','remove','-y',*packages],check=True)
PY
  modprobe -r nvidia_drm nvidia_modeset nvidia_uvm nvidia || true
  depmod -a
  modprobe nvidia
fi
nvidia-smi
useradd --system --home-dir /opt/triage/service-home --create-home --shell /usr/sbin/nologin triagesvc || id triagesvc
for group in video render; do
  if getent group "$group" >/dev/null; then usermod -aG "$group" triagesvc; fi
done
/usr/bin/python3 -m venv /opt/triage/venv
/opt/triage/venv/bin/pip install --disable-pip-version-check \
  'vllm==0.8.5' 'transformers==4.51.3' 'huggingface-hub==0.30.2' \
  'numpy==1.26.4' 'gymnasium==1.4.0' 'aiohttp==3.14.5'
cat > /opt/triage/cloud_files.py <<'PY'
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.parse
import urllib.request
import uuid

ROOT=Path('/opt/triage')
def metadata(path):
    req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/'+path,headers={'Metadata-Flavor':'Google'})
    with urllib.request.urlopen(req,timeout=10) as response:return response.read().decode()
def request(url,data=None,method=None):
    token=json.loads(metadata('instance/service-accounts/default/token'))['access_token']
    req=urllib.request.Request(url,data=data,method=method,headers={'Authorization':'Bearer '+token,'Content-Type':'application/octet-stream'})
    with urllib.request.urlopen(req,timeout=90) as response:return response.read()
def download():
    bucket=metadata('instance/attributes/triage-bucket')
    expected=metadata('instance/attributes/triage-source-sha256')
    data=request(f'https://storage.googleapis.com/storage/v1/b/{bucket}/o/input%2Fsource.tar.gz?alt=media')
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Source bundle checksum mismatch')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        for member in archive.getmembers():
            if member.name.startswith('/') or '..' in Path(member.name).parts or member.issym() or member.islnk():raise ValueError('Unsafe bundle path')
        archive.extractall(ROOT/'app')
def backup():
    bucket=metadata('instance/attributes/triage-bucket')
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
        folder=ROOT/'app/results/runs/live-learned-demo'
        if folder.exists():archive.add(folder,arcname='live-learned-demo')
        if (ROOT/'provenance.json').exists():archive.add(ROOT/'provenance.json',arcname='provenance.json')
    data=buffer.getvalue()
    name='results/'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
    base=f'https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?uploadType=media&name='
    request(base+urllib.parse.quote(name+'.tar.gz',safe=''),data)
    request(base+urllib.parse.quote(name+'.sha256',safe=''),(hashlib.sha256(data).hexdigest()+'\n').encode())
    print('Saved result backup',name,flush=True)
def cleanup():
    try:backup()
    finally:
        project=metadata('project/project-id')
        region=metadata('instance/zone').split('/')[-1].rsplit('-',1)[0]
        router=metadata('instance/attributes/triage-router')
        request(f'https://compute.googleapis.com/compute/v1/projects/{project}/regions/{region}/routers/{router}',method='DELETE')
        print('Removed this demo NAT router',flush=True)
if __name__=='__main__':
    import sys
    {'download':download,'backup':backup,'cleanup':cleanup}[sys.argv[1]]()
PY
/usr/bin/python3 /opt/triage/cloud_files.py download
chown -R root:root /opt/triage/app
find /opt/triage/app -type d -exec chmod 755 {} +
find /opt/triage/app -type f -exec chmod 644 {} +
/opt/triage/venv/bin/python - <<'PY'
import json, subprocess
import torch, vllm
from huggingface_hub import snapshot_download
assert torch.cuda.is_available(), 'CUDA is required; CPU fallback is disabled'
torch.ones(1,device='cuda').sum().item()
assert torch.__version__.split('+')[0]=='2.6.0',torch.__version__
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',allow_patterns=['*.json','*.safetensors','*.txt','LICENSE'])
with open('/opt/triage/provenance.json','w') as f:
    json.dump(dict(model='Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,vllm=vllm.__version__,driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()),f,indent=2)
PY
mkdir -p /opt/triage/app/results/runs/live-learned-demo
chown -R triagesvc:triagesvc /opt/triage/cache /opt/triage/app/results
umask 077
/usr/bin/python3 - <<'PY'
import secrets
from pathlib import Path
key=secrets.token_urlsafe(32)
Path('/opt/triage/access-key.txt').write_text(key+'\n')
Path('/opt/triage/controller.env').write_text('TRIAGE_DEMO_TOKEN='+key+'\nTRIAGE_DEMO_ORIGIN=https://hennyi-yin.github.io\n')
PY
cat > /etc/systemd/system/triage-vllm.service <<'UNIT'
[Unit]
After=network-online.target
Wants=network-online.target
[Service]
User=triagesvc
Environment=HF_HOME=/opt/triage/cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ExecStart=/opt/triage/venv/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --tokenizer-revision 7ae557604adf67be50417f59c2c2f167def9a775 --host 127.0.0.1 --port 8000 --dtype half --max-model-len 24576 --no-enable-chunked-prefill --max-num-batched-tokens 24576 --max-num-seqs 32 --gpu-memory-utilization 0.70 --enforce-eager --disable-log-requests --uvicorn-log-level warning
Restart=on-failure
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT
cat > /etc/systemd/system/triage-live.service <<'UNIT'
[Unit]
After=triage-vllm.service
Requires=triage-vllm.service
[Service]
User=triagesvc
WorkingDirectory=/opt/triage/app
Environment=PYTHONPATH=/opt/triage/app:/opt/triage/app/src PYTHONUNBUFFERED=1
EnvironmentFile=/opt/triage/controller.env
ExecStart=/opt/triage/venv/bin/python -m experiments.live_learned_demo --port 4174
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
curl -fL --retry 3 https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
chmod 755 /usr/local/bin/cloudflared
cat > /etc/systemd/system/triage-tunnel.service <<'UNIT'
[Unit]
After=triage-live.service network-online.target
Requires=triage-live.service
[Service]
User=triagesvc
ExecStart=/usr/local/bin/cloudflared tunnel --url http://127.0.0.1:4174 --no-autoupdate --protocol http2
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
cat > /etc/systemd/system/triage-backup.service <<'UNIT'
[Service]
Type=oneshot
ExecStart=/usr/bin/python3 /opt/triage/cloud_files.py backup
UNIT
cat > /etc/systemd/system/triage-backup.timer <<'UNIT'
[Timer]
OnBootSec=60
OnUnitActiveSec=120
Unit=triage-backup.service
[Install]
WantedBy=timers.target
UNIT
cleanup_time=$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/triage-cleanup-at)
cleanup_calendar=$(date -u -d "$cleanup_time" '+%Y-%m-%d %H:%M:%S UTC')
cat > /etc/systemd/system/triage-network-cleanup.service <<'UNIT'
[Service]
Type=oneshot
ExecStart=/usr/bin/python3 /opt/triage/cloud_files.py cleanup
UNIT
cat > /etc/systemd/system/triage-network-cleanup.timer <<UNIT
[Timer]
OnCalendar=$cleanup_calendar
Persistent=true
Unit=triage-network-cleanup.service
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now triage-vllm.service triage-backup.timer triage-network-cleanup.timer
for attempt in $(seq 1 120); do
  if curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >/opt/triage/models.json; then
    systemctl enable --now triage-live.service triage-tunnel.service
    touch /opt/triage/setup.ready
    echo LIVE_BACKEND_READY
    exit 0
  fi
  sleep 5
done
echo 'Model readiness timeout'
touch /opt/triage/setup.failed
exit 1
