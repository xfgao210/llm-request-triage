import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def runner(monkeypatch):
    kit = Path(__file__).resolve().parents[1]/'repro/real-backend-seed7'
    monkeypatch.syspath_prepend(str(kit))
    spec = importlib.util.spec_from_file_location('reproduction_runner', kit/'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, kit


def test_training_subset_has_new_plan_without_modifying_export(monkeypatch, tmp_path):
    module, kit = runner(monkeypatch)
    source = kit/'artifacts/six-seeds/plan.json'
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    commands = []
    monkeypatch.setattr(module, 'verify', lambda: None)
    monkeypatch.setattr(module.subprocess, 'call', lambda command: commands.append(command) or 0)
    monkeypatch.setattr(sys, 'argv', ['run.py','train','--six-seeds','--train-seed','37',
                                     '--output-root',str(tmp_path)])
    with pytest.raises(SystemExit) as exit:
        module.main()
    assert exit.value.code == 0
    command = commands[0]
    plan = json.loads(Path(command[command.index('--plan')+1]).read_text())
    original = json.loads(source.read_text())
    assert plan.pop('seeds') == [37]
    original.pop('seeds')
    assert plan == original
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_new_seed_rejects_historical_artifact_set(monkeypatch):
    module, _ = runner(monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['run.py','evaluate','--complete','--seed','37'])
    with pytest.raises(SystemExit) as exit:
        module.main()
    assert exit.value.code == 2
