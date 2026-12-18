"""Local result reconstruction from redacted receipts, no prompts or completion strings."""
import sys,os,json,csv,itertools,statistics,hashlib,collections,math
from pathlib import Path
src=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
read=lambda n:json.loads((src/n).read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for line in (src/'SHA256SUMS').read_text().splitlines():
 h,k=line.split('  ');assert sha(src/k)==h
means=statistics.mean
def fmt(v):
 if type(v)==float:return '%.3f'%v
 if isinstance(v,(dict,list)):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
 return v
def csvout(name,rows):
 if not rows:return
 with (dest/(name+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader()
  for r in rows:w.writerow({k:fmt(v)for k,v in r.items()})
def md(rows,fields):
 def formatrow(vs):return '| '+' | '.join(str(fmt(v)) for v in vs)+' |'
 return '\n'.join([formatrow(fields.values()),formatrow(['---']*len(fields))]+[formatrow([r[k] for k in fields])for r in rows])
index=read('manifest.json');diag=read('diagnostic.json')
w=read('widths.json');pairs=read('comparisons.json')
csvout('widths',w);csvout('diagnostic',diag)
csvout('first_chain',read('chain.json'))
csvout('history_cross',[{k:v for k,v in row.items()if k!='stats'}for row in pairs])
csvout('historical_against_ar',read('rep2.json')+read('rep3.json'))
abl=[]
for run in sorted({x['run']for x in w}):
 v=index[run];y=[t for t in w if t['run']==run];a=[t for t in pairs if t['run']==run and t['kind']=='ar']
 def ratio(seq,p):return f'{sum(bool(p(t))for t in seq)}/{len(seq)}' if seq else '—'
 signal=lambda l:ratio([t for t in y if t['kind']==l],lambda t:t['logits_ne'])
 abl.append(dict(run=run,card=v['device'],setting=v['fix'],repeat=signal('repeat'),suffix=signal('suffix'),boundary=signal('boundary'),sweep=signal('sweep'),flush=signal('early-merge'),ar=ratio(a,lambda t:t['logits']['ne']),ops=' '.join(sorted({t['first']for t in y if t['first']}))))
csvout('ablations',abl)
(dest/'diagnostics.md').write_text('# 数值对照\n\n各格为完整词表分数有差异的比较数 / 可比较数。多种对照复用同一个快照，不能相加当作独立样本。\n\n'+md(abl,dict(run='记录',card='卡',setting='设置',repeat='重复',suffix='拒绝后缀',boundary='重点宽度',sweep='宽度扫描',flush='提前合并',ar='单行 AR'))+'\n')
names={'ar':'A1','fixed3':'B','linear11':'C','lean11':'D'}
if (src/'swapped.json').exists():csvout('swapped',read('swapped.json'))
for stage in ['short','long','panel']:
 if not all((src/(stage+str(d)+'_rows.json')).exists()for d in (0,1)):continue
 rows=[];allr=[]
 for d in (0,1):
  base=stage+str(d)
  data=read(base+'_rows.json')
  kln={(k,m):v for k,m,v in map(json.loads,(src/(base+'_kln.jsonl')).read_text().splitlines())}
  for a in read(base+'_independent.json'):
   temp=[r for r in data if r['method']==a['method'] and r['band']==a['group']]
   assert len(temp)==a['num'] and sum(t['decode_tokens'] for t in temp)==a['decoded']
   assert math.isclose(a['throughput'],a['decoded']/sum(t['decode_seconds'] for t in temp),rel_tol=1e-11)
   assert a['exact_ids']==sum(t['vs_ar']['status'] in ('end','equal') for t in temp)
  for r in data:
   k=r['key'];m=r['method'];z=kln[k,m]
   r.update(k=sum(t[0]for t in z),L=sum(t[1]for t in z),N=sum(t[2]for t in z))
   if m!='ar':assert r['N']==r['output_tokens']-1 and len(z)==r['rounds'] and r['L']+r['rounds']-r['N']==r['clip']
   row={field:r[field]for field in 'key band fold device rep method input_sha256 output_sha256 input_tokens output_tokens first_tokens decode_tokens cap clip unemitted rounds k L N finish raw_sha round_sha original_sha old_n old_end'.split()}
   for f in ['old_cmp','vs_ar']:
    for field,item in r[f].items():row[f+'_'+field]=item
   rows.append(dict(**row,dup4_pct=r['dup4']*100,ttft_s=r['ttft'],decode_s=r['decode_seconds'],total_s=r['seconds'],decode_tps=r['decode_tokens']/r['decode_seconds']))
   allr.append(r)
 assert len(rows)==dict(short=40,long=16,panel=512)[stage]
 assert len(set((r['key'],r['rep'],r['method'])for r in rows))==len(rows)
 csvout(stage+'_pairs',rows)
 sums=[];delta=[]
 for band in ['speed8','speed32','all']:
  for method in names:
   a=[t for t in allr if t['method']==method and (t['band']==band or band=='all')]
   if not a:continue
   tn=lambda f:sum(r[f] for r in a)
   new=tn('decode_tokens')/tn('decode_seconds');old=tn('old_decode')/tn('old_time')
   rn=tn('rounds')
   exact=lambda c:sum(r[c]['exact']for r in a)
   both=lambda c:len({r['key']for r in a}-{r['key']for r in a if not r[c]['exact']})
   sums.append(dict(band=band,method=names[method],cases=len(a),prompts=len(set(r['key'] for r in a)),exact=exact('vs_ar'),all_cards_exact=both('vs_ar'),old_exact=exact('old_cmp'),old_both=both('old_cmp'),eos=sum(r['finish']['type']=='stop'for r in a),limit=sum(r['finish']['type']=='length'for r in a),dup4=means(r['dup4']for r in a)*100,tokens=tn('output_tokens'),tokens_per_prompt=tn('output_tokens')/len(a),seconds=tn('seconds'),decode=tn('decode_tokens'),decode_s=tn('decode_seconds'),tps=new,prior_tps=old,vs_old_pct=(new/old-1)*100,rounds=rn,mean_k=tn('k')/rn if rn else '—',mean_L=tn('L')/rn if rn else '—',mean_N=tn('N')/rn if rn else '—'))
   same=[r for r in a if r['old_cmp']['exact']]
   if same:
    calc=lambda t,s:sum(r[t]for r in same)/sum(r[s]for r in same)
    ot=calc('old_decode','old_time');nt=calc('decode_tokens','decode_seconds')
    delta.append(dict(band=band,method=names[method],rows=len(same),prompts=len(set(t['key']for t in same)),prior=ot,new=nt,relative_pct=100*(nt/ot-1)))
 csvout(stage+'_summary',sums)
 if stage=='panel':
  csvout('same_text_cost',delta)
  paired=[]
  for band in ('speed8','speed32','all'):
   s={r['method']:r for r in sums if r['band']==band}
   for a,b in [('B','A1'),('C','B'),('D','B'),('C','A1'),('D','A1')]:
    x,y=[{(r['key'],r['device']):r for r in allr if names[r['method']]==m and (r['band']==band or band=='all')}for m in (a,b)]
    assert set(x)==set(y)
    good=[k for k in x if x[k]['output_sha256']==y[k]['output_sha256'] and x[k]['finish']==y[k]['finish']]
    rates=lambda r:r['decode_tokens']/r['decode_seconds']
    ratios=[rates(x[k])/rates(y[k]) for k in x]
    paired.append(dict(band=band,ratio=a+'/'+b,matched=len(x),identical=len(good),aggregate_pct=100*(s[a]['tps']/s[b]['tps']-1),median_pair_pct=100*(statistics.median(ratios)-1),wins=sum(v>1 for v in ratios)))
  csvout('speedups',paired)
  (dest/'panel.md').write_text('## 自由生成\n\n'+md(sums,dict(band='档',method='方法',cases='请求',all_cards_exact='两卡均同 A1 的题数',old_both='两卡均同本方法旧版的题数',eos='EOS',limit='触顶',dup4='重复 %',mean_N='交付/轮',tps='tok/s',prior_tps='旧版 tok/s',vs_old_pct='变化 %'))+'\n\n## 速度比\n\n'+md(paired,dict(band='档',ratio='比较',matched='配对',identical='同输出',aggregate_pct='合计变化 %',median_pair_pct='逐对中位变化 %',wins='更快请求数'))+'\n')
 print(stage,len(allr),[(x['method'],x['all_cards_exact'],x['old_both'],round(x['tps'],3))for x in sums if x['band']=='all'])
