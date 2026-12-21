"""Rebuild summary CSVs from public records without loading any model or private files."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'results'
PREV = ROOT / 'kda_mtp_p26_p27_20261219_1012'
OFF = ROOT / 'kda_mtp_p33a_overnight_20261219_2258'
BASE = ROOT / 'kda_mtp_baselines_20261220_1117'
DRAFT = ROOT / 'kda_draft_quality_20261220_1429'
FAST = ROOT / 'kda_fastmtp_20261220_1633'
SWEEP = ROOT / 'kda_fastmtp_ablation_20261220_1848'
ARMS = ('A', 'R4')
BANDS = ('8K', '32K')


def rows(path):
    with path.open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp))


def read(path):
    return json.loads(path.read_bytes())


def check_table(path, data, write):
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(data[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    if write:
        path.write_text(buf.getvalue(), encoding='utf8')
    else:
        assert buf.getvalue() == path.read_text(encoding='utf8'), path


def dimensions():
    items = rows(OFF / 'decisions.csv')
    by_arm = defaultdict(dict)
    anchors = {r['prefix_sha'] for r in rows(OFF / 'anchor_alignment.csv')}
    labels = {r['prefix_sha']: int(r['L']) for r in rows(OFF / 'anchor_labels.csv')}
    assert labels.keys() == anchors
    assert all((labels[r['prefix_sha']] == 3) == bool(int(r['hit'])) for r in items)
    assert len(anchors) == 124 and len(items) == 3100
    for r in items:
        by_arm[r['method']][r['prefix_sha']] = r
    assert len(by_arm) == 25 and all(g.keys() == anchors for g in by_arm.values())
    for r in rows(OFF / 'offline.csv'):
        if r['mode'] == 'oracle':
            continue
        key = {'top45': 'top45', 'threshold': 'free_action'}[r['mode']]
        subset = [v for v in by_arm[r['method']].values() if int(v[key])]
        assert len(subset) == int(r['go'])
        assert sum(int(v['hit']) for v in subset) == int(r['hits'])
    assert len(rows(OFF / 'alignment.csv')) == 54 and len(rows(OFF / 'alignment_pairs.csv')) == 14
    print('P3.3a: 124 anchors, 25 methods. Only the offline decisions are rechecked.')


def check_timing(r):
    assert int(r['total_ns']) == int(r['ttft_ns']) + int(r['decode_ns'])
    assert int(r['decode_ns']) > 0 and int(r['rounds']) > 0


def ratio(group, numer, denom):
    return sum(int(r[numer]) for r in group) / sum(int(r[denom]) for r in group)


def paused(write):
    plan = rows(BASE / 'panel.csv')
    jobs = {r['id']: r for r in plan}
    got = rows(BASE / 'requests.csv')
    assert len(jobs) == len(plan) == 1792 and len(got) == len({r['id'] for r in got}) == 1243
    assert len({r['protocol_sha'] for r in got}) == 1
    closed = defaultdict(list)
    for r in got:
        assert all(r[k] == s for k, s in jobs[r['id']].items())
        check_timing(r)
        assert int(r['n']) == int(r['first_n']) + int(r['decode_n'])
        if r['closed'] == '1':
            closed[r['key'], r['rep'], r['gpu']].append(r)
    assert sum(map(len, closed.values())) == 1192
    paired = [g for g in closed.values() if len(g) == 7]
    assert len(paired) == 168
    for g in paired:
        assert len({r['batch'] for r in g if r['method'] != 'A'}) == 1
        assert ''.join(sorted(r['method'] for r in g)) == 'ABCDEFG'
        assert len({(r['input_sha'], r['output_sha'], r['n'], r['stop']) for r in g}) == 1
    output = []
    for band, m in itertools.product(BANDS, 'ABCDEFG'):
        group = [r for g in paired for r in g if r['band'] == band and r['method'] == m]
        output.append(dict(band=band, method=m, requests=len(group), prompts=len({r['key'] for r in group}),
                           decode_tps=round(1e9 * ratio(group, 'decode_n', 'decode_ns'), 6),
                           end_to_end_tps=round(1e9 * ratio(group, 'n', 'total_ns'), 6)))
    check_table(BASE / 'common.csv', output, write)
    print('Paused: 1243 sealed, 1192 from closed engines, 168 complete matched sets.')


def speed(ref, write):
    speed_rows = rows(FAST / 'speed_requests.csv')
    counts = Counter()
    seen = set()
    for r in speed_rows:
        v = ref[r['key']]
        assert (r['length'], r['reason']) == (v['n'], v['end'])
        assert all(r[x] == v[x] for x in ('input_sha', 'output_sha'))
        assert int(r['decode_n']) + 1 == int(r['length'])
        assert r['band'] == v['cell'].split('-')[0]
        check_timing(r)
        arm, rep, k = r['arm'], int(r['rep']), int(r['k'])
        assert k in range(1, 6) and arm in ARMS and rep in (1, 2, 3)
        idx = (arm, rep, k, r['key'])
        assert idx not in seen
        seen.add(idx)
        counts[arm, rep] += 1
    reps = [i for i in (1, 2, 3) if all(counts[a, i] == 160 for a in ARMS)]
    assert len(seen) == 960 and reps == [1, 2, 3]
    assert len({r['sha'] for r in speed_rows}) == len(speed_rows)
    raw, summary = [], []
    for band, arm, k in itertools.product(BANDS, ARMS, range(1, 6)):
        for rep in reps:
            group = [r for r in speed_rows if (r['band'], r['arm'], int(r['k']), int(r['rep'])) ==
                     (band, arm, k, rep)]
            assert len(group) == 16
            raw.append(dict(band=band, arm=arm, k=k, rep=rep,
                            tokens=sum(int(r['length']) for r in group),
                            decode_tokens=sum(int(r['decode_n']) for r in group),
                            decode_tps=1e9 * ratio(group, 'decode_n', 'decode_ns'),
                            end_to_end_tps=1e9 * ratio(group, 'length', 'total_ns'),
                            rounds=sum(int(r['rounds']) for r in group),
                            N=ratio(group, 'decode_n', 'rounds')))
        out = dict(band=band, arm=arm, k=k, repeats=len(reps))
        for col in ('decode_tps', 'end_to_end_tps', 'N'):
            values = [r[col] for r in raw[-len(reps):]]
            out[col] = statistics.median(values)
            out[col + '_min'] = min(values)
            out[col + '_max'] = max(values)
        summary.append(out)
    check_table(FAST / 'speed_reps.csv', raw, write)
    check_table(FAST / 'speed_summary.csv', summary, write)
    print('FastMTP: verified', len(seen), 'A1-matched timings. Complete repeats:', reps)


def ablation(ref, write):
    old = {(r['key'], r['anchor']): r for r in rows(FAST / 'native_scores.csv') if r['arm'] == 'R4'}
    native = rows(SWEEP / 'native_scores.csv')
    models = [r['tag'] for r in read(SWEEP / 'to_native.json')['models']]
    heads = {arm: {} for arm in models}
    for r in native:
        arm = r['arm']
        key = (r['key'], r['anchor'])
        assert key not in heads[arm] and r['prefix_sha'] == old[key]['prefix_sha']
        assert 0 <= int(r['L15']) <= 15
        if arm == 'old_R4':
            assert all(r[n] == old[key][n] for n in ('candidate_sha', 'L15'))
        heads[arm][key] = r
    assert len(native) == 738 and len(old) == 246
    assert all(set(g) == set(old) for g in heads.values())
    for r in rows(SWEEP / 'short_chain.csv'):
        score = int(heads[r['arm']][r['key'], r['anchor']]['L15'])
        assert int(r['L_equal']) == (int(r['accepted']) == min(score, int(r['k'])))
    out = []
    for arm, by_key in heads.items():
        for band in BANDS:
            subset = [i for i in old if ref[i[0]]['cell'].startswith(band)]
            have = [i for i in subset if i in by_key]
            row = dict(arm=arm, band=band, actual=len(have), expected=len(subset))
            if have:
                for tag, data in [('head', by_key), ('old_R4_same', old)]:
                    y = [int(data[i]['L15']) for i in have]
                    for k in [5, 8, 15]:
                        row[f'{tag}_L{k}'] = statistics.mean(min(k, v) for v in y)
                    for k in [3, 4, 5]:
                        row[f'{tag}_ge{k}'] = statistics.mean(v >= k for v in y)
            out.append(row)
    check_table(SWEEP / 'native_progress.csv', out, write)
    print('Ablation: matched starts', {arm: len(v) for arm, v in heads.items()})


def main():
    if not __debug__:
        raise RuntimeError('Run checks with assertions enabled.')
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true', help='regenerate the four derived CSVs')
    args = ap.parse_args()
    dimensions()
    paused(args.write)
    for root in (DRAFT, FAST, SWEEP):
        script = {DRAFT: 'verify_quality.py', FAST: 'verify_tables.py', SWEEP: 'recompute.py'}[root]
        cmd = [sys.executable, '-B', HERE / root.name / script, root]
        if root == SWEEP:
            cmd.extend(['--reference', PREV / 'natural.csv'])
        subprocess.run(cmd, check=True)
    ref = {r['key']: r for r in rows(PREV / 'natural.csv') if r['arm'] == 'A1' and r['repeat'] == '1'}
    assert len(ref) == 32
    speed(ref, args.write)
    ablation(ref, args.write)
    subprocess.run([sys.executable, '-B', HERE / SWEEP.name / 'check_final_pair.py',
                    FAST, SWEEP, '--reference', PREV / 'natural.csv'], check=True)
    subprocess.run([sys.executable, '-B', HERE / 'prepare_inputs.py'], check=True)
    if not args.write:
        for root in (OFF, BASE, DRAFT, FAST, SWEEP):
            for line in (root / 'CHECKSUMS.sha256').read_text().splitlines():
                sha, file = line.split('  ', 1)
                assert hashlib.sha256((root / file).read_bytes()).hexdigest() == sha, file
        print('All published result hashes verified.')


if __name__ == '__main__':
    main()
