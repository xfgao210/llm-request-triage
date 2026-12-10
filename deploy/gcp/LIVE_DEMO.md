# Temporary GPU presentation host

`start-live-demo.sh` configures a disposable GPU VM for the existing live learned
switch controller. It performs no training and never forces mode changes.
The pinned model revision, saved selector, workload, SLO, drop cap, and 32-client
limit are the same as the local full-run demo. Serving timings depend on the GPU
and backend and should not be pooled with earlier experiments.

## Provisioning requirements

- Use an explicit budget and an absolute Compute Engine termination time with
  termination action `DELETE`. Enable boot-disk auto-deletion and disable automatic
  VM restart. Configure the deadline before creating the VM.
- Use a private VM, an isolated subnet, Cloud NAT for outbound downloads/tunneling,
  and SSH restricted to the IAP address range. Model port 8000 and controller
  port 4174 bind to loopback and require no inbound public firewall rule.
- The VM identity needs object viewer and object creator on its private result
  bucket. Grant router deletion only for this demo's specific NAT router, with
  an expiring IAM condition. It needs no project-wide Compute administrator role.
- Set OAuth scope `cloud-platform`; IAM permissions above restrict what the VM
  can actually access. Enable uniform bucket access and public-access prevention.
- Upload a source tarball containing `src`, the controller/admission modules,
  live dashboard assets, and the saved six-seed NPZ checkpoints plus `plan.json`.
  Store it at `gs://BUCKET/input/source.tar.gz` and record its SHA256.

Required VM metadata:

| Key | Value |
| --- | --- |
| `startup-script` | Contents of `start-live-demo.sh` |
| `triage-bucket` | Private bucket name |
| `triage-source-sha256` | SHA256 of uploaded source archive |
| `triage-router` | This VM region's disposable NAT router name |
| `triage-cleanup-at` | Absolute UTC timestamp after the presentation, before VM deletion |

The tested base environment for the earlier V100 study was the official DLVM
image `pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261111`. Its minimum disk size is
100 GB; allow space for an isolated venv and model cache. The startup script
replaces the incompatible open NVIDIA module when necessary and installs pinned
vLLM 0.8.5 / Torch 2.6.0 in that venv. CPU fallback is disabled.

## Connect and verify

Wait for `/opt/triage/setup.ready`. Inspect `/opt/triage/setup.log` and systemd
services `triage-vllm`, `triage-live`, and `triage-tunnel` through IAP SSH.
The generated access key is in `/opt/triage/access-key.txt`, readable by root.
The temporary HTTPS origin appears in the `triage-tunnel` journal. Retrieve both
privately; never commit them or put the key in a URL.

Enter the origin and key in the GitHub Pages live tab. Validate unauthorized API
calls are rejected, then run a real request workload and inspect completion/error
accounting and the actual selector transitions. A successful connection does not
guarantee a particular switch or a performance improvement.

## Results and shutdown

Every two minutes, the root-owned backup service uploads only request-run results
and backend provenance to the private bucket, with a paired SHA256 object. Model
weights and controller credentials are excluded. The serving services run as a
separate unprivileged account rather than the SSH administrator.

At `triage-cleanup-at`, the VM backs up results and deletes its own NAT router.
Compute Engine separately deletes the VM and its boot disk at the configured
termination time, even if the initiating computer disconnects. Verify both timers
and the IAM condition before relying on this shutdown path.

Download and verify the latest archive before deleting the bucket. Then remove
only this run's remaining subnet, firewall, network, conditional IAM bindings,
service account, and custom role. Record cleanup checks; a stopped VM alone does
not show that disks, NAT addresses, or retained result objects were removed.
