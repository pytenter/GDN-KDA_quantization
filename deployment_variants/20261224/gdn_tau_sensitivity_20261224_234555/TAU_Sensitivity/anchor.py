"""A post-run diagnostic against the previous same-prompt FULL40 results. No historic clocks."""
from plan import *
KEY='model dataset unit turn gpu'.split()
FIELDS={'input':'input_sha256 input_tokens history_sha256','output':'output_sha256 output_tokens stop',
        'policy':'rounds accepted proposed decisions one_more depth_hist'}
def fingerprint(row):
    return {**{k:row[k] for k in KEY},
            **{name:sha(raw([str(row[k]) for k in names.split()])) for name,names in FIELDS.items()}}
def compare(rows):
    def key(r):return tuple(r[k] for k in KEY)
    bank=csvread(PACK/'data/anchor040.csv')
    base={key(r):r for r in bank}
    items=[]
    for r in rows:
        if r['arm']!=REF:continue
        v=fingerprint(r);old=base[key(r)]
        items.append({**{k:r[k] for k in KEY},**{field+'_ok':int(old[field]==v[field]) for field in FIELDS}})
    need(len(items)==len(bank)==len(base)==96 and {key(r) for r in items}==set(base),'anchor coverage')
    return items
def summary(items):
    n=len(items)
    counts=[sum(x[k+'_ok'] for x in items) for k in FIELDS]
    label = '三项均复现了原有摘要。' if min(counts)==n else '**出现历史差异，需核查 anchor_check.csv 后再解释结果。**'
    return (f'\n\n## 0.40 历史一致性核查\n\n同卡同题与上次 FULL40 匹配的输入为 {counts[0]}/{n}，输出为 {counts[1]}/{n}，'
            f'轮次、接受量、判断次数、补齐次数和选深分布的组合摘要为 {counts[2]}/{n}。'+label+
            '核查在本轮计时结束后进行，不含旧耗时。相同的计数摘要不能保证逐轮动作顺序相同。\n').encode()
