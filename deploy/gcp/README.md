# Real-backend experiments on GCP

For the interactive dashboard backend, see [Temporary GPU presentation host](LIVE_DEMO.md).

The completed experiments used one V100-SXM2-16GB with pinned Qwen2.5-0.5B-Instruct
weights. Start with the [results notebook](../../notebooks/dynamic_switching_results.ipynb),
[six-seed report](../../results/real-training-six-seeds-20261130/README.md), and
[portable reproduction kit](../../repro/real-backend-seed7/README.md).

## Scripts

- `prepare-training-env.sh`: install the proprietary driver, pinned Python environment,
  and model on a CPU VM before allocating the GPU.
- `start-v100-training.sh`: validate the V100 and start the pinned vLLM backend.
- `run-real-training.sh`: train/evaluate policies under systemd, periodically back up
  results, upload a checksummed final archive, and shut down.
- `launch-real-training.py`: create private temporary infrastructure, transfer the
  prepared source bundle, enforce an absolute VM deletion deadline, collect the
  final archive, and attempt resource cleanup.

## Prepare and launch

Use an authenticated Google Cloud CLI account with the required project permissions,
Compute API, billing, and V100 quota. The controller creates billable resources.
Choose an explicit budget, runtime, project, and SSH username before invoking it.
The controller's hourly allowance is an estimate, not a billing-enforced spending cap.

Build a source bundle from the repository root. The portable plan includes the
selected trace windows, so the full raw BurstGPT CSV is not needed for this plan.
This fresh run uses seeds 7, 17, and 27; it does not recreate historical recovery.

```python
from pathlib import Path
import tarfile

with tarfile.open("training-bundle.tar.gz", "w:gz") as bundle:
    for path in Path("src").rglob("*.py"):
        bundle.add(path, arcname=path.as_posix())
    for name in ("real_admission.py", "train_real_backend.py"):
        bundle.add("experiments/" + name, arcname="experiments/" + name)
    bundle.add("deploy/gcp/run-real-training.sh", arcname="deploy/gcp/run-real-training.sh")
    bundle.add("repro/real-backend-seed7/artifacts/complete/plan.json", arcname="plan.json")
```

```bash
python deploy/gcp/launch-real-training.py   --project YOUR_PROJECT_ID --ssh-user YOUR_SSH_USER --zone us-central1-a   --budget-usd 40 --max-hours 10   --bundle training-bundle.tar.gz   --constraints repro/real-backend-seed7/artifacts/packages.txt   --output results/runs/gcp-training-control
```

Use a fresh output directory. The service account has object access only to its
private result bucket. The VM uses IAP SSH and no public IP. Read `run.json` and
`operations.log` in the controller output for resource names and progress.

The controller saves and verifies the final archive before deleting the temporary
VM/disk and service account and restoring the subnet setting. Inspect cleanup
explicitly after interruption. The private result bucket remains for recovery:
verify local archive checksums and extracted results before deleting it. A stopped
VM alone does not prove disks, buckets, or other resources have been removed.

Changing an existing VM's absolute termination time requires stopping it first.
Restarting a stopped V100 depends on available GPU inventory. Partial runs and
infrastructure diagnostics must remain separate from completed policy comparisons.
