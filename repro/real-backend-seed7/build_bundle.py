"""Create a self-contained source/artifact ZIP, excluding credentials and raw logs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def build(root, output):
    files = set(root.glob('src/**/*.py'))
    files.update(root.glob('experiments/*.py'))
    files.update(root.glob('scripts/**/*.py'))
    files.update(root/'experiments'/name for name in (
        'real_admission.py', 'train_real_backend.py', 'evaluate_real_backend.py',
        'prepare_real_training.py'))
    files.update(root/'experiments'/name for name in (
        'summarize_real_backend.py','plot_real_backend_summary.py','analyze_real_switching.py'))
    files.update(root/'tests'/name for name in (
        'test_real_admission.py', 'test_real_training.py', 'test_real_evaluation.py'))
    files.update(root/'tests'/name for name in ('test_real_summary.py','test_real_training_restore.py',
                                               'test_real_switching_diagnostics.py','test_reproduction_runner.py'))
    files.update(p for p in (root/'repro/real-backend-seed7').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    files.update(root/name for name in (
        'pyproject.toml', '.dockerignore', 'docs/real_backend_training.md',
        'results/real-training-seed7-20261126/README.md'))
    if (root/'LICENSE').exists():
        files.add(root/'LICENSE')
    complete = root/'results/real-training-three-seeds-20261128'
    if complete.exists():
        files.update(p for p in complete.iterdir() if p.is_file())
    for folder in ('real-training-six-seeds-20261130','real-switching-diagnostics-20261202'):
        files.update(p for p in (root/'results'/folder).iterdir() if p.is_file())
    files.add(root/'notebooks/dynamic_switching_results.ipynb')
    for relative in ('real-backend-v100-20261125/summary.csv',
                     'traffic8x-peak-standard/summary.csv',
                     'policy-selector-pressure/kv_only/summary.csv',
                     'policy-selector-pressure/standard/summary.csv'):
        files.add(root/'results'/relative)
    for relative in ('real-backend-v100-20261125/README.md',
                     'real-training-recovery-diagnostic/README.md',
                     'real-training-seeds17-27-recovery-20261128/README.md'):
        files.add(root/'results'/relative)
    for name in ('kv_pressure_study.md','pressure_policy_selector.md','traffic_8x.md'):
        files.add(root/'docs'/name)
    manifest = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(files)}
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root,
                          capture_output=True, text=True, check=True).stdout.strip()
    receipt = dict(base_git_commit=head, working_tree_snapshot=True,
                   note='Source hashes describe the included working files, not a published commit.',
                   files=manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files):
            archive.write(p, p.relative_to(root).as_posix())
        archive.writestr('BUNDLE-MANIFEST.json', json.dumps(receipt, indent=2)+'\n')
        archive.writestr('START-HERE.txt',
            'Read repro/real-backend-seed7/README.md first.\n'
            'Verify artifacts: python repro/real-backend-seed7/verify.py\n'
            'Container recipe is provided; no built or GPU-tested Docker image is included.\n')
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix+'.sha256').write_text(digest+'  '+output.name+'\n')
    print(json.dumps(dict(path=str(output), files=len(files), bytes=output.stat().st_size,
                         sha256=digest), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('dist/llm-triage-seed7-reproduction.zip'))
    args = p.parse_args()
    build(Path(__file__).resolve().parents[2], args.output.resolve())
