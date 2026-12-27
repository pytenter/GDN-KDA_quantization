"""Reproduce the public dual-4090 quality tables on CPU without loading a model."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
CODE = HERE / 'code'
RESULT = HERE.parents[2] / 'results' / HERE.name
OUT = RESULT / 'delivered'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_list(folder, filename, omit=()):
    for row in (folder / filename).read_text(encoding="utf-8").splitlines():
        expected, name = row.split('  ', 1)
        if name in omit:
            continue
        path = folder / name
        check(path.resolve().is_relative_to(folder.resolve()), 'Invalid path in manifest')
        check(digest(path) == expected, f'Checksum mismatch for {name}')


def verify_zip(archive, files):
    with zipfile.ZipFile(archive) as z:
        check(sorted(z.namelist()) == sorted(files), 'Unexpected archive contents')
        check(z.testzip() is None, 'Invalid ZIP checksum')
        for member, file in files.items():
            if file is not None:
                check(z.read(member) == file.read_bytes(), f'Mismatch for {member}')


def run(script, folder):
    subprocess.run([sys.executable, "-B", str(script)], cwd=folder, check=True)


def main():
    if not __debug__:
        raise SystemExit('Run with Python assertions enabled.')
    verify_list(HERE, "CHECKSUMS.sha256")
    verify_list(RESULT, "CHECKSUMS.sha256")
    for manifest in ('CHECKSUMS.sha256', 'ARTIFACTS.sha256', 'EXTRA.sha256'):
        verify_list(OUT, manifest)
    meta = json.loads((OUT / 'metadata.json').read_text())
    check(digest(CODE / 'CHECKSUMS.sha256') == meta['generation']['package'], 'Engine package drift')
    # The original manifest identifies private inputs and the task letter as well.
    private = {'data/test.jsonl', 'data/HumanEval.jsonl.gz', 'GDN_Quality_Dual4090_2048_Codex.md'}
    verify_list(CODE, 'CHECKSUMS.sha256', private)
    files = {f'package/{p.name}': p for p in CODE.iterdir()
             if p.suffix in ('.py', '.sh') or p.name == 'CHECKSUMS.sha256'}
    scripts = ('build_report.py', 'review_raw.py', 'recheck_summary.py')
    files.update({f'audit/{name}': OUT / name for name in scripts})
    files['说明.md'] = None
    verify_zip(OUT / 'Quality_Dual2048_code.zip', files)
    data = ('CHECKSUMS.sha256', 'REPORT.md', 'metadata.json', 'paired.csv',
            'paper.tex', 'recompute.py', 'scores.csv', 'summary.csv')
    verify_zip(OUT / 'Quality_Dual2048_Results.zip',
               {'Quality_Dual2048_Results/' + f: OUT / f for f in data})
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        dest = root / 'delivered'
        shutil.copytree(OUT, dest)
        run(dest / 'recompute.py', dest)
        run(dest / 'recheck_summary.py', dest)
        run(dest / 'build_report.py', root)
        for name in ('质量复核报告.md', 'A0_A1_differences.csv'):
            check(digest(dest / name) == digest(OUT / name), f'Report drift for {name}')
    print('PASS: published scripts, both archives, tables and A0/A1 differences verified.')


if __name__ == '__main__':
    main()
