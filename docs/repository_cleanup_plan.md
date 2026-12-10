# Repository cleanup review

Reviewed and approved December 10, 2026. The seven reviewed merged remote
branches were deleted with one atomic push and per-branch SHA leases. Local main
was fast-forwarded. Two local caches were moved into a reversible archive.
No feature branches were merged during the initial branch cleanup. The later
backend integration and prototype removal are recorded below.

## Current state

- Main project: `xfgao210/llm-request-triage`.
- Reviewed dashboard branch head before the documentation cleanup: `cb5d87a`.
- Remote main: `f2a4d30`. Local main was 78 commits behind; it now matches remote main.
- There were 13 remote branches before cleanup; 6 remain. The original working tree was clean.
- At review time the dashboard branch was 28 commits ahead of and 6 commits behind remote main.
  Four of those commits belong to the backend study; 24 add the dashboard/demo.
- PR #16 was open at the initial review and was later merged on December 10.
  The dashboard/demo follow-up is tracked in PR #18; check those PRs for current status.
- Eight personal helper branches were already deleted on December 3. Their
  receipt and recovery bundle remain in `tmp/branch-cleanup-review/`.

## Branch review

Unique commits below mean commits not reachable from `origin/main`, checked
using Git ancestry. A merged PR alone is not sufficient evidence for deletion.
Tip authors are not treated as branch owners.

| Branch | Reviewed head | Unique commits | Related PR | Proposed action |
| --- | --- | ---: | --- | --- |
| `burstgpt_3` | fafa1259 | 0 | #14, merged | Deleted after user approval; backed up |
| `codex/local-results-dashboard` | cb5d87ac | 28 | No matching PR found | Keep; 24 demo commits above backend branch; no PR found |
| `codex/real-llm-backend` | 71d8676b | 4 | #16, open | Keep; open PR #16, 4 commits absent from main |
| `evaluation-engine` | 127731f9 | 0 | #2, merged | Deleted after user approval; backed up |
| `feature/burstgpt-prompts` | 9600f528 | 0 | #17, merged | Deleted after user approval; backed up |
| `feature/ltr-ranker` | b88b5b1e | 0 | #15, merged | Deleted after user approval; backed up |
| `feature/output-length-ranking` | 34fb3834 | 1 | No matching PR found | Keep; 1 commit absent from main; inspect with author |
| `feature/rl-env` | c43214fc | 0 | #7, merged | Deleted after user approval; backed up |
| `feature/simulator-core` | b10ee409 | 0 | #3, merged | Deleted after user approval; backed up |
| `gh-pages` | e455935b | 1 | No matching PR found | Keep until legacy deployment usage is verified |
| `main` | f2a4d304 | 0 | No matching PR found | Keep |
| `queue-pressure-switch` | 5617b786 | 2 | No matching PR found | Keep; 2 commits absent from main, teammate work |
| `tech-design` | edaa9af3 | 0 | #1, merged | Deleted after user approval; backed up |

The seven merged candidates were shared/team branches and were deleted after
user approval of this review. All seven heads were rechecked before deletion. Keep the exact head SHAs in the inventory; re-fetch and
recheck them immediately before deleting anything. A branch that advances after
this review must be reviewed again.

## Preserve the public dashboard

Keep `hennyi-yin/llm-triage-dashboard`, especially its `main` branch and Pages
workflow. The active site is deployed from this separate repository:
https://hennyi-yin.github.io/llm-triage-dashboard/.

The original project's Pages endpoint returned HTTP 404 for the current account;
that does not establish whether the historical `gh-pages` branch is unused.
Do not delete it until its deployment role is confirmed.

## File organization

| Area | Proposed treatment |
| --- | --- |
| `src/`, `tests/`, `configs/`, `experiments/`, `scripts/` | Keep current import paths. Organize entry points through documentation before moving modules. |
| `dashboard/` | Keep the application, validators, and live launcher together. Document saved replay and live inference as separate flows. |
| `deploy/gcp/` | Keep cloud deployment/reproduction scripts. Temporary credentials and per-session state stay outside tracked files. |
| `notebooks/dynamic_switching_results.ipynb` | Retain as the results narrative; keep its evidence paths valid. |
| Other `notebooks/` | Keep the team's simulation workflows; they are separate experiments, not redundant copies. |
| `results/real-training-six-seeds-20261130/` | Present as the final full-study report. |
| `results/live-demo-seed27-20261207/` | Keep live-demo measurements separate from full-study results. |
| Other `results/` folders | Index as historical, diagnostic, simulation, or intermediate evidence. Do not delete failed-run evidence that explains recovery history. |
| `repro/real-backend-seed7/` | Keep self-contained plans/checkpoints, artifact hashes, and supported historical artifact sets. |
| Standalone contribution prototype | Removed at the user's request after cleanup approval. The shared calibration moved to `configs/profiles/`; the Git history retains the prototype. |
| `docs/`, root README | Add a short navigation index for final results, reproduction, demo, and historical work. Replace stale PR-review-order text only after checking current PR state. |

The tracked files total only about 14 MB. The most visible duplication is
intentional evidence packaging, not a large storage problem. Exact duplicates
were recorded in `tmp/repository-cleanup-20261210/inventory.json`.

Do not deduplicate `repro` and `results` by deleting matching files: the
reproduction verifier checks the artifact manifest, the bundle builder copies
specific paths, and the notebook reads historical three-seed and final six-seed
artifacts. Any future relocation must update all references and hashes together.

## Local-only candidates

These paths had no tracked files. They were moved into the local archive:

- `.pytest_cache/`: generated test cache, approximately 34 KB.
- `triage/__pycache__/`: the old `triage/` directory contains only generated
  bytecode, approximately 88 KB, with no source files.

Keep these until separately reviewed:

- `dist/`: contains four reproduction ZIPs and their SHA256 files. Preserve the
  final six-seed bundle; verify the others are reproducible before archiving them.
- `.venv-week1/`: approximately 88 MB; confirm no historical workflow still uses it.
- `llm_request_triage.egg-info/`: generated package metadata; removal can affect
  editable installation metadata until the package is reinstalled.
- `tmp/`: do not bulk-delete. It includes private access/authentication state,
  collected GPU evidence, Git recovery bundles, SDKs, and the separate Pages
  checkout. Archive verified experiment results and keep recovery backups before
  selecting individual obsolete scratch folders.
- `results/runs/`, local raw/processed data, and model directories: preserve until
  their archives, checksums, and reproduction dependencies are checked.

Local cache removal does not simplify the GitHub repository; these paths are
already ignored. Do not mix it with deleting tracked experiment evidence.

## Remaining integration work

1. Completed: delete the seven approved merged remote branches after verifying
   unchanged heads, main ancestry, and the Git recovery bundle.
2. Completed: fast-forward local main to `f2a4d30`; retain the current work branch.
3. Completed: merge PR #16 after reconciling the ranker and real-backend DQN
   schema interfaces, preserving both dependency groups, and validating the
   simulator/ranker/backend checkpoint paths.
4. The dashboard, live demo, and cleanup follow-up are tracked in PR #18.
   The standalone Pages repository remains operational during integration.
5. Add documentation indexes for final versus historical experiments. Keep
   runtime paths stable in this first organization pass.
6. After the relevant PRs merge, recheck ancestry and then review retirement of
   `codex/real-llm-backend` and `codex/local-results-dashboard`.
7. Completed: move the two local caches into
   `tmp/repository-cleanup-20261210/quarantined-caches/`. Recursive deletion was
   blocked by environment policy, so the files remain recoverable. Raw evidence,
   environments, and reproduction archives remain intact.

## Backup and validation

A complete Git bundle of current local and fetched remote refs was created and
passed `git bundle verify`. It backs up Git history and refs, not ignored local
files, credentials, raw data, or working-tree changes.

- Bundle: `tmp/repository-cleanup-20261210/branches.bundle`
- SHA256: `df785a1d77dcddd65837a1f071c130b674a33ee03192d8c3f9b9da8b748ac6ab`
- Execution receipt: `tmp/repository-cleanup-20261210/execution-receipt.json`
- Machine-readable review: `tmp/repository-cleanup-20261210/plan.json`
- Branch/file inventory: `tmp/repository-cleanup-20261210/inventory.json`

Before a later deletion, ensure the approved head SHA still matches. For
recovery, restore a named branch from the verified bundle into a separate
checkout first. Do not rewrite main or delete public deployment branches as part
of routine cleanup.

No runtime behavior changed, so training or GPU experiments were not rerun.

## Follow-up: remove the standalone contribution

The user subsequently requested removal of the complete legacy contribution
folder and its active references. The 43 original tracked paths were removed;
the calibration JSON used by shared simulator tests was relocated unchanged to
`configs/profiles/`. Current documentation and agent integration examples now
point to shared modules. Calibration tests require the relocated fixture instead
of silently skipping when it is missing.

Historical source-path strings and hashes in `results/week1/provenance.json`
remain unchanged and are explained by the adjacent README. They are historical
identifiers, not active dependencies. Final study results, real-backend
checkpoints, notebooks, and reproduction artifacts were retained. The old local
folder, including ignored scratch data, was moved into an ignored recovery
backup under `tmp/repository-cleanup-20261210/legacy-contribution-backup/`.

## Integration review

The backend merge reconciles `features` / `feature_names` and
`state_dim` / `feature_count` so both the ranker and saved real-backend models
remain supported. All 40 saved reproduction artifact hashes and all 12 final
checkpoint inference checks passed. The complete dashboard/cleanup tree passed
320 tests and 12 subtests locally, with 5 optional tests skipped. No paid GPU
jobs were launched during this review. PR #16's Linux/Windows CI passed before
merge; PR #18 records the dashboard follow-up checks.
