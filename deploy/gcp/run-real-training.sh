#!/bin/bash
# Run under a systemd service on the VM; independent of the browser/SSH session.
set -Eeuo pipefail
cd "${TRIAGE_WORKDIR:-/opt/triage/training}"
exec > >(tee -a training.log) 2>&1
export PYTHONPATH="$PWD/src:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
nvidia-smi > hardware.txt
cp /opt/triage/v100-packages.txt packages.txt

backup() {
  if [ -d results ]; then
    gcloud storage rsync --recursive --exclude='.*\.part.*' results "$TRIAGE_BUCKET/results" --quiet
  fi
  gcloud storage cp training.log "$TRIAGE_BUCKET/training.log" --quiet
}
finish() {
  code=$?
  set +e
  trap - EXIT
  [ -z "${backup_pid:-}" ] || kill "$backup_pid" 2>/dev/null || true
  printf '%s\n' "$code" > training-exit-code.txt
  backup || true
  tar -czf final-results.tar.gz results training.log training-exit-code.txt config.json plan.json hardware.txt packages.txt
  sha256sum final-results.tar.gz > final-results.sha256
  # Shut down only after attempting to preserve final results. The cloud cutoff
  # is independent of this script and remains in force if uploading fails.
  if gcloud storage cp final-results.tar.gz final-results.sha256 training-exit-code.txt "$TRIAGE_BUCKET/" --quiet; then
    # Optional narrowly scoped self-deletion. The VM identity must have get/delete
    # on this one temporary instance, and no permission to manage other VMs.
    if [ -n "${TRIAGE_VM:-}" ]; then
      gcloud compute instances delete "$TRIAGE_VM" --zone="$TRIAGE_ZONE" \
        --project="$TRIAGE_PROJECT" --async --quiet || true
    fi
  fi
  shutdown -h now
}
trap finish EXIT
(
  while true; do
    sleep 60
    backup || true
  done
) &
backup_pid=$!
/opt/triage/v100-venv/bin/python -u -m experiments.train_real_backend \
  --plan plan.json --output results --deadline "$TRIAGE_TRAIN_DEADLINE"
