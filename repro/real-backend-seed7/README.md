# Real-backend reproduction kit

## Final six-seed results

Seeds 7, 17, 27, 37, 47, and 57 are complete. The [final report](../../results/real-training-six-seeds-20261130/README.md)
supersedes the earlier mean gain: learned switching reaches 17.44% attainment at
8x versus 16.00% for FCFS, while mean P95 latency is worse. Burst switching
averages 6.49%. The [queue diagnostic](../../results/real-switching-diagnostics-20261202/README.md)
finds late drops, large admission waits, and a no-switch run that still differs
from FCFS. No stable advantage has been established.

`artifacts/six-seeds/` contains a portable plan, twelve selected checkpoints,
source lineage, and final summaries. Parameter arrays are unchanged; exported
metadata binds checkpoints to the portable plan while retaining original hashes.
All 40 artifact files are covered by `artifacts.sha256.json`.

```sh
python repro/real-backend-seed7/verify.py
bash repro/real-backend-seed7/run-compose.sh smoke --six-seeds --seed 7
for seed in 7 17 27 37 47 57; do
  bash repro/real-backend-seed7/run-compose.sh evaluate --six-seeds --seed "$seed"
done

# Fresh training: one seed per run; the full six-seed training exceeds 10 hours.
# Set the cloud budget and resource cutoff separately before running.
bash repro/real-backend-seed7/run-compose.sh train --six-seeds --train-seed 37 --max-hours 4
```

Each run writes a fresh output directory. Train other seeds in separate runs
by changing `--train-seed`; native evaluation adds `--multipliers 1 8 --max-hours 2`.
These are new reproduction attempts, not guarantees of identical outcomes.
The container image remains unbuilt and GPU-unvalidated. The original directory
and Docker tag are retained for compatibility. `--complete` selects the historical
three-seed snapshot; no artifact-set flag selects historical seed 7.

## Historical three-seed update

All three seeds are now complete. The earlier 61.18% burst-switching result did
not reproduce. See [the complete report](../../results/real-training-three-seeds-20261128/README.md)
before citing the historical table below. The primary 8x means are 16.22% for
FCFS, 11.67% for DQN, 9.50% for burst switching, and 22.43% for learned switching,
with substantial variation across the three selected checkpoints.

`artifacts/complete/` contains a portable plan, all six selected checkpoints,
and the combined summaries. Model parameters are unchanged; exported checkpoint
metadata binds each file to the portable plan and retains its source plan/file
hashes. The complete plan uses one-second client idle keepalive and has no
dependency on the private recovery directories used during the cloud run.

```sh
# Replay each selected seed at 8x using the stabilized transport.
bash repro/real-backend-seed7/run-compose.sh evaluate --complete --seed 7
bash repro/real-backend-seed7/run-compose.sh evaluate --complete --seed 17
bash repro/real-backend-seed7/run-compose.sh evaluate --complete --seed 27

# Optional: include native timing for a selected seed.
bash repro/real-backend-seed7/run-compose.sh evaluate --complete --seed 17 --multipliers 1 8 --max-hours 2

# Optional: train all three seeds from scratch under the portable plan.
# Set your own cloud budget and resource cutoff separately.
bash repro/real-backend-seed7/run-compose.sh train --complete --max-hours 10
```

Fresh training under the standardized transport is a new reproduction attempt;
it does not recreate the historical recovery sequence or guarantee identical
weights/timings. Seeds 7/17 originally trained with a longer idle keepalive;
seed 27 was retrained after the transport fix. Primary 8x comparisons used the
same stabilized transport for all three selected models.

The commands without `--complete` retain the historical seed-7 artifact set.
The directory and Docker tag keep their original names for compatibility. The
Docker image is still an unbuilt, GPU-unvalidated recipe; the successful cloud
experiments used a VM virtual environment. The following sections describe the
historical seed-7 run and its original reference values.

This kit corresponds to the V100 experiment completed on November 26, 2026:
18 admission-DQN training episodes, 12 selector training episodes, validation
checkpoint selection, and frozen evaluation of four policies. Only seed 7 was
completed in that original run. Qwen weights stayed fixed; training updated the admission policy and
the FCFS/DQN selector.

## Contents and validation status

- `Dockerfile`, `compose.yaml`: container build configuration, with dependencies
  constrained by the original complete `packages.txt`. No Docker image has been
  built or published; the container workflow has not been validated on a GPU.
- `artifacts/plan.json`: the exact run plan, including arrival times and token
  lengths for the selected windows. The full BurstGPT CSV is not required.
  Source hashes are retained; original prompt text is not included.
- `artifacts/*-best.npz`: two validation-selected checkpoints for frozen replay.
- `artifacts/summary.csv`, `episodes.jsonl`: original result summaries.
- `artifacts/provenance.json`, `hardware.txt`, `packages.txt`: original
  configuration and environment records.
- `artifacts.sha256.json`: artifact checksums. The source ZIP also includes
  per-file hashes and a separate ZIP checksum.
- `expected-results.png`: a chart of the original run, without repeated trials
  or confidence intervals.

The original experiment ran in a VM Python virtual environment, rather than this
Docker image. The container configuration helps transfer the environment; its
Linux base image tag is not pinned to a digest, so it is not a byte-identical VM
snapshot. The host driver is not included. After the first successful build and
GPU validation, export the actual image using the instructions below.

## Inspect results without a GPU

Run from the repository root or the root of the extracted ZIP:

```sh
python repro/real-backend-seed7/verify.py
python repro/real-backend-seed7/report.py --six-seeds
```

These commands only verify and read saved results. They do not call a model,
create cloud resources, or train policies.

Reference results for the 8x peak-heavy replay:

| Policy | On time / arrivals | Attainment | P95 completion latency |
| --- | ---: | ---: | ---: |
| FCFS | 2944 / 10435 | 28.21% | 10.45 s |
| Admission DQN | 3167 / 10435 | 30.35% | 10.38 s |
| Burst switching | 6384 / 10435 | 61.18% | 8.33 s |
| Learned switching | 3231 / 10435 | 30.96% | 13.54 s |

The original 15-minute arrival window is compressed into 112.5 seconds. Input
and output token lengths and the five-second SLO stay fixed. Attainment includes
dropped requests in its denominator. `goodput_rps` includes on-time completions
during drain and must not be pooled with the simulator's in-window throughput.
The original run recorded 105,759 requests across 69 episodes, with zero request
errors.

## GPU requirements

The original hardware was a Tesla V100-SXM2-16GB with driver 580.178.04,
Torch 2.6.0 / CUDA 12.4, vLLM 0.8.5 V0, and a pinned Qwen2.5-0.5B-Instruct
revision. The scripts explicitly require a V100 to avoid presenting a different
hardware configuration as an equivalent reproduction. The original VM was
n1-standard-4 (4 vCPU, 15 GB RAM), with a 150 GB boot disk. Image builds require
additional disk space; 150 GB is not the container image size. Image builds,
initial model downloads, and cold starts are excluded from replay measurements.

Use Linux x86_64, Docker Engine, Compose V2, and a configured NVIDIA Container
Toolkit. Check that the host's `nvidia-smi` works first. V100 requires the
proprietary NVIDIA kernel driver; the open module is unsuitable. See the
[Docker GPU documentation](https://docs.docker.com/compose/how-tos/gpu-support/)
and [vLLM container documentation](https://docs.vllm.ai/en/v0.8.5.post1/deployment/docker.html).
Use a dedicated experiment GPU host instead of changing drivers on teammates'
everyday computers.

## Quick frozen replay

Run all commands from the repository or ZIP root. The first run needs network
access to install dependencies and download the 0.5B-parameter model. After the
download, serving starts in offline mode. No service port is published to the
host.

```sh
# Verify saved artifacts without using a GPU.
python repro/real-backend-seed7/verify.py

# Check serving and token accounting with three training-window requests.
# Containers are stopped automatically when the command exits.
bash repro/real-backend-seed7/run-compose.sh smoke

# Load original checkpoints and replay four policies at 8x, without learning.
bash repro/real-backend-seed7/run-compose.sh evaluate

# Optional: replay both 1x and 8x. The four 1x arrival windows alone take one hour.
bash repro/real-backend-seed7/run-compose.sh evaluate --multipliers 1 8 --max-hours 2
```

Outputs go to `results/runs/reproduction/<mode>-<UTC-time>-<random-suffix>/`.
Successful completion requires `completed: true` in `status.json`; request
`errors` should be zero. The script stops on request errors and retains written
records. Timings may vary; identical floating-point results are not expected.
Before evaluation, the script checks checkpoint feature schemas, seeds, kinds,
and plan hashes, rejecting incompatible simulator checkpoints.

For troubleshooting:

```sh
docker compose -f repro/real-backend-seed7/compose.yaml logs --tail 100 backend
docker compose -f repro/real-backend-seed7/compose.yaml down
```

The wrapper runs `down` on exit and retains the model-cache volume for reuse.
**Stopping containers does not stop or delete a GCP VM.** This kit does not
create cloud resources or enforce a billing cap. On GCP, the VM owner must set
an appropriate cloud runtime limit and budget before starting, then stop or
delete the VM afterward. `--max-hours` limits the experiment process and does
not replace a cloud resource deadline.

## Train seed 7 from scratch

```sh
bash repro/real-backend-seed7/run-compose.sh train --max-hours 4
```

This uses the original seed-7 plan with fresh policy initialization. It reruns
18 DQN and 12 selector training episodes, checkpoint selection, and frozen
evaluation without overwriting the bundled checkpoints. The original recovery
run took about two hours and 39 minutes; this is a reference, not a runtime
guarantee. Base images, dependency resolution, host load, and GPU differences
may affect results. The process stops and retains partial results if its time
budget runs out. To add seeds 17/27, create a separate experiment plan and
record its hash instead of modifying the original artifacts.

## Share a container image

Perform this step on an experiment machine with Docker and a V100. First run
the smoke check, then frozen evaluation, and save the environment records.
Once validated, export the image actually built on that machine:

```sh
docker image inspect llm-triage-seed7:repro > seed7-image-inspect.json
docker save -o llm-triage-seed7-image.tar llm-triage-seed7:repro
sha256sum llm-triage-seed7-image.tar > llm-triage-seed7-image.tar.sha256

# On a teammate's GPU host, after receiving the image tar and source ZIP:
sha256sum -c llm-triage-seed7-image.tar.sha256
docker load -i llm-triage-seed7-image.tar
docker compose -f repro/real-backend-seed7/compose.yaml up -d --wait backend
docker compose -f repro/real-backend-seed7/compose.yaml run --rm runner smoke
docker compose -f repro/real-backend-seed7/compose.yaml down
```

The tar does not include host drivers, a GPU, the model-cache volume, or new
experiment outputs. Teammates still need to download the model on first use.
For registry publication, validate the image on the same GPU machine first,
then record its published digest. No registry image has been published, and no
paid VM or VM image has been retained.

## Interpretation and limitations

In this run, the burst rule exceeded FCFS attainment by 32.97 percentage points;
the learned selector did not beat the rule. There is only one seed and one
test replay per policy. The peak-heavy cohort was inspected previously and is
not a fresh holdout. Content consists of synthetic tokens preserving trace
lengths, so these results do not measure answer quality. All four policies
scored 1058/1061 on frozen validation, which offered little separation. Next
steps should include multiple seeds and unseen overloaded windows. See the
[original run report](../../results/real-training-seed7-20261126/README.md).

## Build a sharing ZIP

From a Git checkout, with an unused output path:

```sh
python repro/real-backend-seed7/build_bundle.py --output dist/llm-triage-seed7-reproduction.zip
```

The bundle includes reproduction source, the plan, selected checkpoints,
environment records, summaries, and documentation. It excludes cloud
credentials, account permissions, private SSH files, and raw
per-request records. Full archives remain in the local audit
directory. ZIP source comes from the current working directory;
`BUNDLE-MANIFEST.json` records each file's SHA-256. It is not a published Git
commit. These checksums detect transfer corruption; they are not independent
signature authentication.
