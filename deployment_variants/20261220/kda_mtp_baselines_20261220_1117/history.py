"""Separate historical replication: never include any old timing in the current estimators."""
from pathlib import Path
import csv,hashlib,json,sys,statistics
p=Path(sys.argv[1]);old=Path(sys.argv[2])
def read(f):return list(csv.DictReader(f.open()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def total(v,key):return sum(int(x[key]) for x in v)
def rate(v):return 1e9*total(v,'decode_n')/total(v,'decode_ns')
def ms(v):return total(v,'decode_ns')/total(v,'rounds')/1e6
assert sha(old/'models.json')==sha(p/'models.json')
cur=read(p/'requests.csv')
ref=read(old/'requests.csv')
matched={(x['key'],x['rep'],x['method']):x for x in cur if x['source']=='prior32'}
checks=[]
for o in ref:
 if o['method'] not in 'ABC':continue
 z=matched[o['key'],o['rep'],dict(A='A',B='B',C='G')[o['method']]]
 assert (o['input_sha'],o['fold'])==(z['input_sha'],z['fold'])
 checks.append(dict(key=o['key'],rep=o['rep'],band=o['band'],now=z['method'],prior=o['method'],input_match=1,
            same_output=int(z['output_sha']==o['output_sha'] and z['n']==o['n'] and z['finish']==o['end']),same_rounds=int(z['rounds']==o['rounds']),
            prior_sha=o['receipt_sha'],current_sha=z['receipt_sha'],prior_decode_ns=o['decode_ns'],current_decode_ns=z['decode_ns']))
assert len(checks)==192
def save(f,data):
 with (p/f).open('w',newline='') as ff:
  w=csv.DictWriter(ff,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
save('history_pairs.csv',checks)
out=[]
for band in ['8K','32K']:
 for name,v in [('P3.1',ref),('prior32',cur),('added96',cur),('all',cur),('GPU0',cur),('GPU1',cur)]:
  if name in ['prior32','added96']:v=[z for z in v if z['source']==name]
  if name.startswith('GPU'):v=[z for z in v if z['gpu']==name[-1]]
  b,c,g=[[z for z in v if z['band']==band and z['method']==a] for a in ('B-C' if name=='P3.1' else 'BCG')]
  assert len(b)==len(g)
  out.append(dict(band=band,population=name,n=len(b)//2,native=rate(b),seg=rate(c) if c else '',ours=rate(g),ours_native=100*(rate(g)/rate(b)-1),ours_seg=100*(rate(g)/rate(c)-1) if c else '',
      native_ms=ms(b),seg_ms=ms(c) if c else '',ours_ms=ms(g),ours_minus_native_us=1000*(ms(g)-ms(b)),ours_minus_seg_us=1000*(ms(g)-ms(c)) if c else '',
      same_rounds=total(b,'rounds')==total(g,'rounds'),ours_N=total(g,'decode_n')/total(g,'rounds'),native_N=total(b,'decode_n')/total(b,'rounds')))
save('history_summary.csv',out)
report=(p/'REPORT.md').read_text().split('## 复核此前的固定两枚对比')[0].rstrip()
report+='\n\n## 复核此前的固定两枚对比\n\n'
report+='同一 C5-11 预测头与成本表的 SHA-256 为 '+sha(old/'models.json')+'。原 P3.1 的 B 是原生固定两枚，C 对应本轮 G。历史只用于复核，未混入本轮主表。原 32 道按题、遍次和方法匹配的 192 条请求中，输入全部吻合，输出及终止一致 '+str(sum(z['same_output'] for z in checks))+' 条，轮数相同 '+str(sum(z['same_rounds'] for z in checks))+' 条。\n\n'
report+='| 长度 | 样本 | 题数 | 原生两枚 | 分段两枚 | Ours | 相对原生 % | Ours − 原生 μs/轮 |\n|---|---|---:|---:|---:|---:|---:|---:|\n'
for r in out:
 seg='—' if r['seg']=='' else '%.3f'%r['seg']
 report+=f"| {r['band']} | {r['population']} | {r['n']} | {r['native']:.3f} | {seg} | {r['ours']:.3f} | {r['ours_native']:+.3f} | {r['ours_minus_native_us']:+.3f} |\n"
report+='\n旧 P3.1 的 Ours-11-K15 两档均选两枚占 100%。该次原生与 Ours 每档总轮数相同，吞吐差来自轮时。旧诊断的 8K、32K 在线控制相对预定同动作分别多 57.327、82.691 μs/轮。Ours-01 和后续 DF0 允许首枚即停，属于不同策略。原 32 题复测可以排除单纯换题带来的差异，但机器、图捕获环境、题序和引擎容量未做单因素干预，不能把变化单独归因于其中一项。\n'
(p/'REPORT.md').write_text(report)
print(sum(z['same_output'] for z in checks),sum(z['same_rounds'] for z in checks))
for r in out:print(r['band'],r['population'],*[round(r[x],3) for x in ('native','ours','ours_native','ours_minus_native_us')])
