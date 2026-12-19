"""Check the published KDA pilot offline, without loading prompts, CUDA or model weights."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

CODE = Path(__file__).resolve().parent
RESULTS = CODE.parents[2] / 'results'
DATA = RESULTS / CODE.name
P27 = RESULTS / 'kda_mtp_p26_p27_20261219_1012'
TRAIN = RESULTS / 'gdn_mtp_component_selection_20261217_2025/training.csv'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify(folder, name='SHA256SUMS'):
    for entry in (folder / name).read_text(encoding='utf-8').splitlines():
        digest, path = entry.split('  ', 1)
        file = (folder / path).resolve()
        if not file.is_relative_to(folder) or sha(file) != digest:
            raise ValueError(f'Checksum mismatch for {path}')


def crosscheck():
    verify(CODE)
    verify(DATA)
    verify(CODE, 'source.sha')
    source = sha(CODE / 'source.sha')
    assert source == json.loads((DATA / 'gate.json').read_bytes())['source']
    sessions = rows(DATA / 'sessions.csv')
    assert len(sessions) == 7 and all(
        x['sha'] == source and x['exit'] == '0' for x in sessions)
    ref = {r['key']: r for r in rows(P27 / 'natural.csv')
           if r['arm'] == 'A1' and r['repeat'] == '1'}
    requests = rows(DATA / 'requests.csv')
    assert len(ref) == 32 and len(requests) == 384
    for row in requests:
        old = ref[row['key']]
        assert all(old[f] == row[f] for f in ('input_sha', 'output_sha', 'n', 'end'))
    extra = rows(DATA / 'extra_inputs.csv')
    train = rows(TRAIN)
    assert len(extra) == len(train) == 128
    for r, original in zip(extra, train, strict=True):
        assert all(r[k] == v for k, v in original.items()) and r['role'] == 'train'
    training = json.loads((DATA / 'training.json').read_bytes())
    assert sha(DATA / 'extra_features.csv') == training['extra_sha']
    print('Source hashes, KDA A1 comparisons and training IDs verified.', flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    crosscheck()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(CODE / 'src'),
               OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0')
    with tempfile.TemporaryDirectory(prefix='kda-p3-') as tmp:
        out = Path(tmp)
        # Do not initialize any output table from the archived answers.
        for name in ('requests.csv', 'rounds.jsonl.gz', 'diagnostics.jsonl.gz',
                     'inputs.csv', 'extra_inputs.csv', 'models.json', 'methods.json',
                     'panel.csv', 'training.json', 'qualification.json', 'oof_actions.csv',
                     'predictions.csv', 'protocol.json'):
            copyfile(DATA / name, out / name)
        inputs = set(out.iterdir())
        for script in ('src/report.py', 'post/diagnose.py', 'post/bounds.py',
                       'post/audit.py', 'finish.py'):
            args = [sys.executable, '-B', CODE / script, out]
            if script == 'post/diagnose.py':
                args.append(P27)
            subprocess.run(args, cwd=out, env=env, check=True)
        generated = set(out.iterdir()) - inputs
        expected = {p.name for p in DATA.glob('T[1-6]_*.csv')} | {
            'by_depth.csv', 'by_repeat.csv', 'diagnostic_pairs.csv', 'prefix_pairs.csv',
            'prefix_diagnosis.csv', 'short_long.csv', 'first_bounds.csv', 'cost_fit.csv',
            'audit.json', 'REPORT.md', 'README.md'}
        assert len(expected) == 17 and {p.name for p in generated} == expected
        for file in sorted(generated):
            if file.read_bytes() != (DATA / file.name).read_bytes():
                raise ValueError(f'Recomputed file differs from archive: {file.name}')
        print('PASS: 17 files reproduced byte for byte, including six tables and REPORT.md.')


if __name__ == '__main__':
    main()
