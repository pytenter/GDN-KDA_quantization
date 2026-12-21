"""Report only complete matched jobs. Keep time, sample size and paired denominator."""
from plan import *
from collections import Counter
def summary(a,names):
 def by(m,card,band):
  return [r for r in a if r['method']==m and r['card']==card and r['band']==band]
 def sp(x,p='decode'):
  return 1e9*sum(r['decode_n' if p=='decode' else 'n'] for r in x)/sum(r[p+'_ns'] for r in x)
 def clock(x):return sum(r['decode_ns'] for r in x)/sum(r['rounds'] for r in x)/1000
 result=[];board=[]
 for name in names:
  gains={};end={};n4=nread=nr=hits=0
  for b in BANDS:
   for c in CARDS:
    x=by(name,c,b);fixed=by('Native3',c,b)
    def ix(z):return sorted((i['key'],i['rep'],i['input_sha'],i['output_sha'],i['n']) for i in z)
    assert ix(x)==ix(fixed) and len({i['key'] for i in x})==2
    q=sp(x)/sp(fixed);gains[b,c]=q;end[b,c]=sp(x,'total')/sp(fixed,'total')
    def count(h):return sum(i[h] for i in x)
    n=count('rounds');n4+=count('k4plus');nr+=n;nread+=count('reads');hits+=count('hit4')
    sec=by('Segmented3',c,b)
    obj=dict(method=name,band=b,card=c,requests=len(x),prompts=len({r['key'] for r in x}),decode_tps=sp(x),e2e_tps=sp(x,'total'),vs_native_pct=100*(q-1),
      vs_seg_pct=100*(sp(x)/sp(sec)-1) if sec else '',e2e_vs_native_pct=100*(end[b,c]-1),rounds=n,mean_k=count('sum_k')/n,
      reads_per_round=count('reads')/n,depth4plus_pct=100*count('k4plus')/n,accepted4=count('hit4'),accepted4_given_attempt_pct=100*count('hit4')/count('k4plus') if count('k4plus') else '',
      us_per_round=clock(x),tokens_per_round=count('decode_n')/n,exploration_rounds=count('explore'),
      extra_vs_seg_us=clock(x)-clock(sec) if name in ('Probe2','Probe3') and sec else '')
    obj.update({f'k{i}':count(f'k{i}') for i in range(1,16)});result.append(obj)
  z=dict(method=name,overall_pct=100*(gmean(gains.values())-1),e2e_pct=100*(gmean(end.values())-1),
    **{b+'_pct':100*(gmean(gains[b,c] for c in CARDS)-1) for b in BANDS},
    **{c+'_pct':100*(gmean(gains[b,c] for b in BANDS)-1) for c in CARDS},
    reads_per_round=nread/nr,depth4plus_pct=100*n4/nr,accepted4=hits,positive_cells=sum(v>1 for v in gains.values()))
  board.append(z)
 board.sort(key=lambda z:(-z['overall_pct'],z['method']))
 eligible=[r for r in board if r['method'] not in ('Native3','Segmented3','Probe2','Probe3')]
 return board,result,[r['method'] for r in eligible[:2]]
def report(out):
 import lib4
 assert lib4.D==out and not sys.flags.optimize
 jobs0=readrows(out/'jobs.csv')
 m=lib4.read(out/'manifest.json');cfg=lib4.read(out/'protocol.json')
 assert lib4.sha(out/'jobs.csv')==m['jobs'] and lib4.sha(out/'protocol.json')==m['protocol']
 msgs=[];seen=set()
 for j in jobs0:
  s=j['stage'];k=j['key'];mth=j['method'];rep=int(j['rep']);unit=f'{k}-{mth}-{rep}'
  assert (s,unit) not in seen and lib4.sealed(s,unit);seen.add((s,unit))
  u=lib4.read(out/s/'receipts'/(unit+'.json'));assert int(u['seq'])==int(j['seq']) and u['package']==cfg['model']
  d=lib4.read(out/u['doc']);ref=lib4.read(lib4.FZ/'raw/AR'/(k+'.json'))
  assert d['ids']==ref['ids'][:int(j['cap'])] and d['rid']==f'p2:{k}:{mth}:r{rep}'
  turns=d['trace']['rounds'];counts=Counter(r['k'] for r in turns)
  assert sum(r['N'] for r in turns)==d['decode_n']
  msgs.append(dict(**j,**{n:d[n] for n in ['input_sha','output_sha','n','decode_n','ttft_ns','decode_ns','total_ns']},rounds=len(turns),
    sum_k=sum(r['k'] for r in turns),reads=sum(len(r.get('actions',[])) for r in turns),explore=sum(bool(r.get('explore')) for r in turns),
    k4plus=sum(r['k']>=4 for r in turns),hit4=sum(r['L']>=4 for r in turns),**{f'k{i}':counts[i] for i in range(1,16)}))
 assert len(seen)==sum(len(lib4.paths(s)) for s in ('naturalA','naturalB'))
 board,detail,shortlist=summary(msgs,cfg['methods'])
 dest=out/'public';write(dest/'requests.csv',msgs);write(dest/'rates.csv',detail);write(dest/'ranking.csv',board)
 lib4.put(dest/'selection.json',dict(phase=cfg['phase'],shortlist=shortlist,development_only=True,matched=len(seen),all_positive_cells=[r['method'] for r in board if r['method'] in shortlist and r['positive_cells']==4]))
 md=['# KDA R8 小样本开发测速','',f"阶段 {cfg['phase']}，{len(msgs)} 条配对计时请求。两卡按题分工。卡内取提交 token 总数除以首包后总耗时，再对四个卡与长度组合的相对吞吐做等权几何平均。", '','|方案|相对原生固定 3|8K|32K|端到端|≥4 的轮次|每轮读回|','|---|---:|---:|---:|---:|---:|---:|']
 md += ['|{method}|{overall_pct:+.3f}%|{8K_pct:+.3f}%|{32K_pct:+.3f}%|{e2e_pct:+.3f}%|{depth4plus_pct:.3f}%|{reads_per_round:.3f}|'.format_map(z) for z in board]
 md+=['','本表只供迭代。初筛后两个入选方案在另一批开发题单独复核。复核不与初筛合并，不作为显著性证据。','Probe2 和 Probe3 读取真实分数，随后固定验证三枚。对应每轮额外时间见 rates.csv 的 extra_vs_seg_us。']
 (dest/'summary.md').write_text('\n'.join(md)+'\n')
 print('\n'.join(md[:9]))
if __name__=='__main__':
 out=Path(sys.argv[1]).resolve()
 sys.path.insert(0,str(out));report(out)
