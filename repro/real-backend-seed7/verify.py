"""Check the saved experiment artifacts using only the Python standard library."""
import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root/'artifacts.sha256.json').read_text())
    for name, expected in manifest.items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Artifact checksum mismatch: {name}')
    plan = json.loads((root/'artifacts/plan.json').read_text())
    assert plan['seeds'] == [7]
    assert len([c for c in plan['cases'] if c['split'] == 'train']) == 18
    test = [c for c in plan['cases'] if c['split'] == 'test']
    assert len(test) == 1 and len(test[0]['requests']) == 10435
    assert test[0]['horizon_s'] == 900
    complete = root/'artifacts/complete/plan.json'
    if complete.exists():
        full = json.loads(complete.read_text())
        assert full['seeds'] == [7,17,27]
        assert full['continuation']['client_keepalive_timeout_s'] == 1.
        for seed in full['seeds']:
            for kind in ('dqn','selector'):
                assert (complete.parent/f'{kind}-seed{seed}-best.npz').is_file()
    final = root/'artifacts/six-seeds/plan.json'
    if final.exists():
        full = json.loads(final.read_text())
        assert full['seeds'] == [7,17,27,37,47,57]
        assert full['continuation']['client_keepalive_timeout_s'] == 1.
        for seed in full['seeds']:
            for kind in ('dqn','selector'):
                assert (final.parent/f'{kind}-seed{seed}-best.npz').is_file()
    print(f'Verified {len(manifest)} artifacts; peak-heavy 10,435 requests per replay.')


if __name__ == '__main__':
    verify()
