import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import proxy_switching as proxy
from llm_triage.rl import ACTIONS, FULL_FEATURE_NAMES
from llm_triage.rl.dqn import DQN
from llm_triage.simulation import HardwareConfig, Request, ServiceProfile, TriageKernel
from llm_triage.workload.burstgpt import sha256


@pytest.fixture
def source_run(tmp_path):
    training, data = tmp_path / "training", tmp_path / "data"
    processed = data / "processed"
    training.mkdir()
    processed.mkdir(parents=True)
    trace = processed / "burstgpt_windows.csv"
    with trace.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "timestamp_s", "source_row", "input_tokens", "true_output_tokens"])
        for i, offset in enumerate((0, 11, 11, 11, 14)):
            writer.writerow(["validation", 1000+offset, i, 16+i*3, 2])
    window = dict(name="validation", group="validation", split="validation",
                  start_timestamp_s=1000, end_timestamp_s=1020, requests=5)
    manifest = dict(source_sha256="source", selected_sha256=sha256(trace),
                    range_config=dict(ranges=[window]))
    manifest_path = processed / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    profile = ServiceProfile(prefill_overhead_s=.001, decode_rate=1000)
    config = dict(hardware=asdict(HardwareConfig(max_batch_size=4)),
                  observation=dict(include_episode_progress=False), rl_candidate_order="length_aware",
                  decisions=dict(max_defers=5, defer_retry_s=.25), slo_s=5)
    record = dict(config=config, selection_split="validation", test_evaluated=False,
                  service_profile=asdict(profile), estimated_output_tokens=2,
                  source_sha256="source", trace_sha256=sha256(trace), manifest_sha256=sha256(manifest_path))
    model = DQN(seed=7)
    for value in model.params.values():
        value.fill(0)
    model.params["b2"][2] = 1  # Prefer DROP: switching genuinely changes behavior.
    metadata = dict(record, seed=7, episode=4, features=list(FULL_FEATURE_NAMES),
                    actions=[a.value for a in ACTIONS])
    checkpoint = training / "dqn_seed7.npz"
    model.save(checkpoint, metadata)
    record["checkpoints"] = [dict(seed=7, episode=4, sha256=sha256(checkpoint))]
    (training / "run.json").write_text(json.dumps(record))
    return training, data, [window]


def test_proxy_uses_visible_input_only_and_rejects_incompatible_profile():
    state = TriageKernel().reset([Request("a", 0, 16, 2, 5)])
    short = replace(state.candidate, request_id="short", input_tokens=2)
    assert proxy.input_length_priority(short) < proxy.input_length_priority(state.candidate)
    assert not hasattr(short, "output_tokens")
    requests = [Request("a", 0, 2, 100, 5), Request("b", 0, 16, 1, 5)]
    proxy.validate_proxy_order(requests, ServiceProfile(), 10)
    flat = ServiceProfile(prefill_quadratic_s=0, decode_context_s=0)
    with pytest.raises(ValueError, match="not equivalent"):
        proxy.validate_proxy_order(requests, flat, 10)


def test_paired_frozen_cases_switch_trace_and_resume(source_run, tmp_path, monkeypatch):
    training, data, windows = source_run
    output = tmp_path / "results"
    checkpoint_hash = sha256(training / "dqn_seed7.npz")
    rows = proxy.run(training, data, output, windows, multipliers=[1], source_bin_s=3)
    assert {r["policy"] for r in rows} == set(proxy.POLICIES)
    assert {r["arrivals"] for r in rows} == {5}
    assert {r["unfinished"] for r in rows} == {0}
    switch = next(r for r in rows if r["policy"] == "proxy_burst_switch")
    assert switch["switch_count"] == 2 and switch["dqn_mode_decisions"] > 0
    assert switch["fcfs_mode_decisions"] > 0
    guarded = next(r for r in rows if r["policy"] == "proxy_queue_guard_switch")
    assert guarded["switch_count"] > 0
    assert guarded["dqn_mode_decisions"] > 0
    guard_changes = json.loads((output / "validation/load_1/proxy_queue_guard_switch/switches.json").read_text())
    assert all(r["total_waiting_count"] <= 8 for r in guard_changes if r["mode"] == "fcfs")
    changes = json.loads((output / "validation/load_1/proxy_burst_switch/switches.json").read_text())
    assert [r["mode"] for r in changes] == ["custom", "fcfs"]
    assert changes[0]["time_s"] >= 11
    assert sha256(training / "dqn_seed7.npz") == checkpoint_hash
    state = json.loads((output / "run.json").read_text())
    assert state["status"] == "completed"
    assert state["callback_cost_in_serving_time"] is False
    assert state["drop_cap"] is None and state["new_rank_feature"] is False
    for policy in proxy.POLICIES:
        timeline = json.loads((output / f"validation/load_1/{policy}/timeline.json").read_text())
        assert sum(t["arrivals"] for t in timeline) == 5
        assert any(t["slo_attainment"] is None for t in timeline)  # Empty bins are not zeros.
    monkeypatch.setattr(proxy, "simulate", lambda *a, **kw: pytest.fail("Cached cases must not replay"))
    assert proxy.run(training, data, output, windows, multipliers=[1], source_bin_s=3) == rows
    with pytest.raises(ValueError, match="new output"):
        proxy.run(training, data, output, windows, multipliers=[8], source_bin_s=3)
    with pytest.raises(ValueError, match="new output"):
        proxy.run(training, data, output, windows, multipliers=[1], source_bin_s=3, queue_recovery_limit=4)
    (output / "validation/load_1/fcfs/switches.json").write_text("changed")
    with pytest.raises(ValueError, match="Cached results changed"):
        proxy.run(training, data, output, windows, multipliers=[1], source_bin_s=3)


@pytest.mark.parametrize("change,match", [
    ("clock", "episode_progress"), ("ordering", "length-aware"), ("count", "counts differ"),
    ("checksum", "checkpoint"),
])
def test_rejects_incompatible_source_or_window(source_run, tmp_path, change, match):
    training, data, windows = source_run
    path = training / "run.json"
    record = json.loads(path.read_text())
    if change == "clock":
        record["config"]["observation"]["include_episode_progress"] = True
    elif change == "ordering":
        record["config"]["rl_candidate_order"] = "fcfs"
    elif change == "checksum":
        record["checkpoints"][0]["sha256"] = "wrong"
    else:
        windows[0]["requests"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=match):
        proxy.run(training, data, tmp_path / "out", windows)


def test_notebook_is_clean_and_reporting_cells_execute(source_run, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.ticker import PercentFormatter
    from IPython.display import display, Image, FileLink

    path = Path(__file__).resolve().parents[1] / "notebooks/colab_burstgpt3_proxy_switching.ipynb"
    notebook = json.loads(path.read_text())
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile(cells[cell["id"]], cell["id"], "exec")
            assert cell["execution_count"] is None and cell["outputs"] == []
    assert "CONFIRM_REPLAY = True" in cells["settings"]
    assert "SCENARIO = 'calm_surge_1h_test'" in cells["settings"]
    assert "WINDOW_SECONDS = 3600" in cells["settings"]
    assert "SOURCE_BIN_SECONDS = 300.0" in cells["settings"]
    assert "QUEUE_RECOVERY_LIMIT = 8" in cells["settings"]
    assert "SCENARIO == 'calm_surge_1h_test'" in cells["preflight"]
    assert "proxy_switching.continuous_calm_surge_window(manifest)" in cells["preflight"]
    training, data, windows = source_run
    output = tmp_path / "notebook_results"
    proxy.run(training, data, output, windows, multipliers=[1])
    scope = dict(Path=Path, json=json, pd=pd, plt=plt, PercentFormatter=PercentFormatter,
                 display=display, Image=Image, FileLink=FileLink, proxy_switching=proxy,
                 RUN_ROOT=output, RUN_NAME="test")
    for name in ("scorecard", "timeline", "export"):
        exec(compile(cells[name], name, "exec"), scope)
    report_dir = output / "three_policy_report"
    assert (report_dir / "proxy_switching_report.html").is_file()
    assert (report_dir / "test_three_policy_report.zip").is_file()
    assert len(list((report_dir / "figures").glob("*.png"))) == 2
    assert len(scope["summary"]) == 3
    assert len(scope["all_summary"]) == 5
    assert "Full saved comparison" in (report_dir / "proxy_switching_report.html").read_text()
    saved = json.loads((output / "run.json").read_text())
    assert sha256(output / "summary.csv") == saved["files"]["summary.csv"]


def test_three_policy_replay_skips_omitted_controls(source_run, tmp_path):
    training, data, windows = source_run
    policies = ["fcfs", "input_length_dqn", "proxy_queue_guard_switch"]
    output = tmp_path / "three"
    rows = proxy.run(training, data, output, windows, multipliers=[1], policies=policies)
    assert [r["policy"] for r in rows] == policies
    assert not (output / "validation/load_1/input_length").exists()
    assert not (output / "validation/load_1/proxy_burst_switch").exists()
    with pytest.raises(ValueError, match="new output"):
        proxy.run(training, data, output, windows, multipliers=[1])


@pytest.mark.parametrize("policies", [[], ["fcfs", "fcfs"], ["unknown"]])
def test_invalid_policy_subset(source_run, tmp_path, policies):
    training, data, windows = source_run
    with pytest.raises(ValueError, match="distinct supported policies"):
        proxy.run(training, data, tmp_path / "bad", windows, policies=policies)


def test_continuous_hour_keeps_original_start_and_all_manifest_bins():
    counts = [91, 1307, 111, 1250, 1653, 1488, 1057, 187, 1196, 1106, 2786, 1096]
    bins = [dict(split="test", start_timestamp_s=23249130+i*300,
                 end_timestamp_s=23249430+i*300, requests=n) for i,n in enumerate(counts)]
    manifest = dict(windows=bins, range_config=dict(ranges=[dict(
        split="test", group="peak_heavy", start_timestamp_s=23076030, end_timestamp_s=23570430)]))
    window = proxy.continuous_calm_surge_window(manifest)
    assert window["start_timestamp_s"] == 23249130
    assert window["end_timestamp_s"] == 23252730
    assert window["requests"] == sum(counts) == 13328
    # No-arrival bins must remain in coverage rather than being compressed out.
    manifest["empty_windows"] = [dict(bins[0], requests=0)]
    manifest["windows"] = bins[1:]
    assert proxy.continuous_calm_surge_window(manifest)["requests"] == 13328-91
    manifest["empty_windows"] = []
    with pytest.raises(ValueError, match="gap-free"):
        proxy.continuous_calm_surge_window(manifest)


def test_continuous_hour_rejects_wrong_split_range():
    manifest = dict(windows=[], range_config=dict(ranges=[dict(
        split="validation", group="peak_heavy", start_timestamp_s=23076030, end_timestamp_s=23570430)]))
    with pytest.raises(ValueError, match="explicit test group"):
        proxy.continuous_calm_surge_window(manifest)
