"""Frozen input-length proxy ordering and causal burst-switch ablation.

No output-length predictor, rank feature, online learning, or switch fitting is
introduced. The source checkpoint must already use length-aware candidate order
and clock-disabled observations. Measured callback CPU cost is diagnostic only:
the simulator does not add it to serving time.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from experiments.adaptation_stress import validate_evaluation_windows
from experiments.baseline_capacity_sweep import (
    diagnose_replay, load_selected_rows, write_csv, write_json,
)
from experiments.run_pipeline import run_lock
from experiments.train_dqn import configured_candidate_order, policy_options
from llm_triage.metrics.time_bins import TimeBins
from llm_triage.rl import RLPolicyCallback
from llm_triage.rl.dqn import DQN
from llm_triage.scheduling import BurstSwitchConfig, BurstSwitchScheduler, FCFSScheduler
from llm_triage.simulation import Action, HardwareConfig, ServiceProfile, simulate
from llm_triage.workload.burstgpt import sha256
from llm_triage.workload.transforms import replay_window


POLICIES = ("fcfs", "input_length", "input_length_dqn", "proxy_burst_switch")


def input_length_priority(view):
    """Causal proxy, with deterministic ties; never reads output truth."""
    return view.input_tokens, view.arrival_time_s, str(view.request_id)


@dataclass(frozen=True)
class InputLengthScheduler:
    priority = staticmethod(input_length_priority)

    def decide(self, state):
        return Action.ADMIT


def validate_proxy_order(requests, profile, estimate):
    """Require the proxy to preserve the checkpoint's estimated-service order.

    With one fixed output estimate and this monotone profile, shorter input is
    shorter estimated service. Reject flat/changed profiles that break that
    equivalence instead of silently evaluating a different candidate ordering.
    """
    lengths = sorted({r.input_tokens for r in requests})
    estimates = [profile.estimate_service_time(n, estimate) for n in lengths]
    if any(b <= a for a, b in zip(estimates, estimates[1:])):
        raise ValueError("Input proxy is not equivalent to checkpoint length-aware ordering")


def make_policies(model, replay, config, switch_config):
    def callback():
        options = policy_options(replay, config["decisions"], config["observation"], "length_aware")
        options["candidate_selector"] = input_length_priority
        return RLPolicyCallback(model, **options)

    return dict(zip(POLICIES, (
        FCFSScheduler(), InputLengthScheduler(), callback(),
        BurstSwitchScheduler(callback(), switch_config),
    )))


def load_inputs(training_dir, data_dir, seed):
    training_dir, data_dir = Path(training_dir), Path(data_dir)
    record_path = training_dir / "run.json"
    record = json.loads(record_path.read_text())
    config = record["config"]
    if record["selection_split"] != "validation" or record["test_evaluated"]:
        raise ValueError("Require a validation-selected source checkpoint")
    if configured_candidate_order(config) != "length_aware":
        raise ValueError("Reuse requires a length-aware-trained checkpoint")
    if config.get("observation", {}).get("include_episode_progress") is not False:
        raise ValueError("Reuse requires episode_progress disabled during training")
    manifest_path = data_dir / "processed/manifest.json"
    trace = data_dir / "processed/burstgpt_windows.csv"
    manifest = json.loads(manifest_path.read_text())
    if (sha256(trace) != manifest["selected_sha256"]
            or record["trace_sha256"] != manifest["selected_sha256"]
            or record["manifest_sha256"] != sha256(manifest_path)
            or record["source_sha256"] != manifest["source_sha256"]):
        raise ValueError("Prepared data differs from checkpoint provenance")
    checkpoint = training_dir / f"dqn_seed{seed}.npz"
    selected = next((c for c in record["checkpoints"] if c["seed"] == seed), None)
    if selected is None or sha256(checkpoint) != selected["sha256"]:
        raise ValueError("Selected checkpoint is missing or changed")
    model, metadata = DQN.load(checkpoint, device="cpu")
    if (metadata.get("seed") != seed or metadata.get("episode") != selected["episode"]
            or metadata.get("config") != config or any(metadata.get(k) != record[k] for k in (
            "trace_sha256", "manifest_sha256", "source_sha256"))):
        raise ValueError("Checkpoint metadata differs from the training record")
    inputs = {str(p.resolve()): sha256(p) for p in (record_path, manifest_path, trace, checkpoint)}
    return record, manifest, trace, model, inputs


def run(training_dir, data_dir, output, windows, *, multipliers=(8,), seed=7,
        switch_config=None, evaluation_split="validation", max_requests=30000,
        source_bin_s=60., ttft_target_s=1., progress_interval_s=30.):
    """Replay four paired controls; resume complete cases, never partial cases."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (not multipliers or len(set(multipliers)) != len(multipliers) or any(
            isinstance(m, bool) or not math.isfinite(m) or m <= 0 for m in multipliers)):
        raise ValueError("Use distinct positive arrival multipliers")
    if type(max_requests) is not int or max_requests < 1:
        raise ValueError("max_requests must be positive")
    if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0
           for v in (source_bin_s, ttft_target_s, progress_interval_s)):
        raise ValueError("Reporting targets and progress interval must be positive")
    switch_config = switch_config or BurstSwitchConfig()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        record, manifest, trace, model, inputs = load_inputs(training_dir, data_dir, seed)
        validate_evaluation_windows(manifest, windows, split=evaluation_split)
        selected = load_selected_rows(trace, windows, allowed_splits=(evaluation_split,))
        if any(len(selected[w["name"]]) != w["requests"] for w in windows):
            raise ValueError("Selected request counts differ from the declared windows")
        if any(len(rows) > max_requests for rows in selected.values()):
            raise ValueError("Window exceeds max_requests; select a smaller whole interval")
        root = Path(__file__).resolve().parents[1]
        sources = [*sorted((root / "src/llm_triage").rglob("*.py")),
                   *(root / "experiments" / name for name in (
                       "proxy_switching.py", "adaptation_stress.py", "baseline_capacity_sweep.py",
                       "train_dqn.py", "run_pipeline.py", "replay_progress.py"))]
        code = {p.relative_to(root).as_posix(): sha256(p) for p in sources}
        identity = json.loads(json.dumps(dict(
            protocol="input_proxy_switching_v1", windows=windows, multipliers=list(multipliers),
            seed=seed, switch_config=asdict(switch_config), evaluation_split=evaluation_split,
            max_requests=max_requests, source_bin_s=source_bin_s, ttft_target_s=ttft_target_s,
            inputs=inputs, code_sha256=code, python=platform.python_version(), numpy=np.__version__,
        ), allow_nan=False))
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = output / "run.json"
        if path.exists() and json.loads(path.read_text())["identity"] != identity:
            raise ValueError("Inputs/code/settings changed; use a new output folder")
        provenance = dict(
            identity=identity, ranking="input length proxy, not predicted output length",
            switch="fixed causal burst thresholds, not a learned selector",
            weights_frozen=True, checkpoint_retrained=False, new_rank_feature=False,
            callback_cost_in_serving_time=False, drop_cap=None,
            interpretation=("Development validation comparison" if evaluation_split == "validation"
                            else "Exploratory reused test windows, not an untouched holdout"),
        )
        write_json(path, dict(status="running", **provenance))
        config = record["config"]
        hardware = HardwareConfig(**config["hardware"])
        profile = ServiceProfile(**record["service_profile"])
        weights = model.copy_weights()
        summaries, timelines = [], []
        for window in windows:
            rows = selected[window["name"]]
            span = window["end_timestamp_s"] - window["start_timestamp_s"]
            for multiplier in multipliers:
                replay = replay_window(rows, slo_s=config["slo_s"], target_rps=len(rows)/span*multiplier,
                                       bounds=(window["start_timestamp_s"], window["end_timestamp_s"]))
                validate_proxy_order(replay.requests, profile, record["estimated_output_tokens"])
                for name, policy in make_policies(model, replay, config, switch_config).items():
                    folder = output / window["name"] / f"load_{multiplier:g}" / name
                    folder.mkdir(parents=True, exist_ok=True)
                    marker = folder / "case.json"
                    saved = json.loads(marker.read_text()) if marker.exists() else {}
                    if saved and saved.get("identity_sha256") != digest:
                        raise ValueError("Cached case has different inputs")
                    if saved.get("status") == "completed":
                        if any(not (folder/f).is_file() or sha256(folder/f) != h
                               for f, h in saved["files"].items()):
                            raise ValueError("Cached results changed")
                        print("Cached:", window["name"], multiplier, name, flush=True)
                        stats = json.loads((folder / "summary.json").read_text())
                        timeline = json.loads((folder / "timeline.json").read_text())
                    else:
                        write_json(marker, dict(status="running", identity_sha256=digest))
                        print("Running:", window["name"], multiplier, name, len(rows), "requests", flush=True)
                        from experiments.replay_progress import ReplayProgress
                        began = time.perf_counter()
                        result = simulate(replay.requests, policy, hardware, profile,
                                          estimated_output_tokens=record["estimated_output_tokens"],
                                          progress_callback=ReplayProgress(name, replay, progress_interval_s),
                                          **config["decisions"])
                        wall = time.perf_counter() - began
                        metrics, diagnostics, timeline, records = diagnose_replay(
                            result, replay, config["slo_s"], source_bin_s/multiplier,
                            ttft_target_s, return_records=True)
                        if ({str(r.request_id) for r in records} != {str(r.request_id) for r in replay.requests}
                                or metrics["unfinished"] != 0):
                            raise RuntimeError("Paired request accounting failed")
                        clock = TimeBins([r["sim_start_s"] for r in timeline] + [replay.horizon_s])
                        bins = [[] for _ in timeline]
                        for r in records:
                            index = clock.index(r.arrival_time_s)
                            if index is None:
                                raise RuntimeError("Arrival outside measurement horizon")
                            bins[index].append(r)
                        for t, cohort in zip(timeline, bins):
                            t.update(arrivals=len(cohort),
                                     slo_attainment=sum(r.slo_met for r in cohort)/len(cohort) if cohort else None,
                                     drop_rate=sum(r.status.value == "dropped" for r in cohort)/len(cohort) if cohort else None)
                        switches = policy.switches if name == "proxy_burst_switch" else []
                        counts = policy.decisions if name == "proxy_burst_switch" else {}
                        stats = dict(window=window["name"], group=window["group"], multiplier=multiplier,
                                     policy=name, seed=seed, wall_seconds=wall,
                                     switch_count=len(switches), fcfs_mode_decisions=counts.get("fcfs", 0),
                                     dqn_mode_decisions=counts.get("custom", 0), **metrics)
                        write_json(folder / "summary.json", stats)
                        write_json(folder / "timeline.json", timeline)
                        write_json(folder / "switches.json", switches)
                        write_csv(folder / "request_diagnostics.csv", diagnostics)
                        files = ("summary.json", "timeline.json", "switches.json", "request_diagnostics.csv")
                        write_json(marker, dict(status="completed", identity_sha256=digest,
                                                files={f: sha256(folder/f) for f in files}))
                        print(f"  SLO={metrics['slo_attainment']:.2%}; drops={metrics['drop_rate']:.2%}; "
                              f"switches={len(switches)}; wall={wall:.1f}s", flush=True)
                    summaries.append(stats)
                    timelines.extend(dict(window=window["name"], multiplier=multiplier, policy=name, **t)
                                     for t in timeline)
        if any(not np.array_equal(weights[k], model.params[k]) for k in weights):
            raise RuntimeError("Frozen policy weights changed")
        if any(sha256(Path(p)) != h for p, h in inputs.items()) or any(
                sha256(root/p) != h for p, h in code.items()):
            raise RuntimeError("Inputs/code changed during replay")
        write_csv(output / "summary.csv", summaries)
        write_csv(output / "timeline.csv", timelines)
        write_json(path, dict(status="completed", **provenance, files={
            f: sha256(output/f) for f in ("summary.csv", "timeline.csv")}))
        return summaries
