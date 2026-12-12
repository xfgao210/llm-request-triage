"""Submission paths work without private data, models, cloud access or inference."""
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_historical_admission_import_is_the_same_shared_runtime():
    from llm_triage.backends import admission as shared
    from experiments import real_admission as legacy
    from experiments import live_learned_demo, train_real_backend, evaluate_real_backend
    for name in legacy.__all__:
        assert getattr(legacy, name) is getattr(shared, name)
    for module in (live_learned_demo, train_real_backend, evaluate_real_backend):
        assert module.RealAdmission is shared.RealAdmission
    assert live_learned_demo.Actor is shared.Actor


def test_saved_simulator_evidence_and_frozen_checkpoint():
    renderer = load_script('render_submission_results')
    datasets, timeline = renderer.verify(renderer.DEFAULT_EVIDENCE)
    assert len(timeline) == 480
    assert all(float(r['slo_attainment']) == 1 and float(r['drop_rate']) == 0 for r in datasets['native'])
    rows = {r['policy']:r for r in datasets['switching_1h']}
    assert int(rows['proxy_queue_guard_switch']['slo_met']) - int(rows['input_length_dqn']['slo_met']) == 475
    assert int(rows['input_length_dqn']['dropped']) - int(rows['proxy_queue_guard_switch']['dropped']) == 1102
    from llm_triage.rl.dqn import DQN
    from llm_triage.rl.observation import FULL_FEATURE_NAMES
    model, metadata = DQN.load(renderer.DEFAULT_EVIDENCE / 'dqn_seed7.npz', feature_names=FULL_FEATURE_NAMES)
    assert metadata['seed'] == 7 and metadata['episode'] == 4
    assert len(model.forward(np.zeros(len(FULL_FEATURE_NAMES)))) == 3


def test_modified_evidence_is_rejected(tmp_path):
    renderer = load_script('render_submission_results')
    shutil.copytree(renderer.DEFAULT_EVIDENCE, tmp_path / 'evidence')
    path = tmp_path / 'evidence/native_summary.csv'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        renderer.verify(tmp_path / 'evidence')


@pytest.mark.parametrize('path', ['/Users/example/private', '/home/example/private',
                                  r'C:\Users\example\private', '/content/drive/MyDrive/private'])
def test_export_rejects_private_paths_on_all_platforms(path):
    exporter = load_script('export_submission_evidence')
    assert exporter.contains_private_path(json.dumps({'path': path}))
    assert not exporter.contains_private_path(json.dumps({'path': 'study/summary.csv'}))


def test_render_submission_results_without_original_run_folders(tmp_path):
    renderer = load_script('render_submission_results')
    # A copied package has no neighboring raw data or ignored run directory.
    evidence = tmp_path / 'evidence'
    shutil.copytree(renderer.DEFAULT_EVIDENCE, evidence)
    renderer.render(evidence, tmp_path / 'report')
    assert len(list((tmp_path / 'report').glob('*.png'))) == 5
    assert (tmp_path / 'report/comparison.csv').is_file()


def test_notebook_submission_branches_and_code_compile():
    for path in (ROOT / 'notebooks').glob('colab*.ipynb'):
        notebook = json.loads(path.read_text(encoding='utf8'))
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            compile(source, str(path), 'exec')
            if 'BRANCH = ' in source:
                assert 'src-layout-integration' not in source
                assert 'BRANCH = "burstgpt_3"' not in source
                assert 'BRANCH = \'queue-pressure-switch\'' not in source


def test_submission_extra_covers_ci_dependencies():
    import tomllib
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    extras = project['optional-dependencies']['submission']
    for required in ('pytest', 'numpy', 'gymnasium', 'aiohttp', 'pandas', 'ipython', 'matplotlib', 'scikit-learn'):
        assert any(value.startswith(required) for value in extras)


def test_readme_is_the_primary_setup_and_run_guide():
    readme = (ROOT / 'README.md').read_text()
    for command in ('python3 -m venv .venv', 'python -m pip install -e ".[submission]"',
                    'python experiments/run_baselines.py', 'python scripts/render_submission_results.py',
                    'node dashboard/server.mjs', 'python -m experiments.live_learned_demo',
                    'python -m pytest -q'):
        assert command in readme
    assert '## Tests and troubleshooting' in readme
    assert 'Expected output:' in readme
    advanced = (ROOT / 'docs/submission_guide.md').read_text()
    assert '[main README](../README.md)' in advanced
    assert 'git clone ' not in advanced


def test_report_explicitly_selects_final_six_seeds(capsys):
    spec = importlib.util.spec_from_file_location('backend_report', ROOT / 'repro/real-backend-seed7/report.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(['--six-seeds'])
    final = capsys.readouterr().out
    assert 'FINAL SIX-SEED STUDY' in final and '17.44%' in final and '16.00%' in final
    assert '61.18%' not in final
    module.main([])
    assert 'HISTORICAL SEED 7 ONLY' in capsys.readouterr().out
