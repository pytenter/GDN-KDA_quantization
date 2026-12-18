"""Independent raw checks on diagnostic replays. Export statistics, top two IDs and counts only."""
import json,hashlib,sys,csv,collections
from pathlib import Path
rd=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main(out):
 seq=[];aud=[];common=[]
 for f in sorted(Path('.').glob('*/out/x/cross/*.json')):
  d=f.parents[3];p=rd(f);rows=p['rows']
  if not p['finished'] or not (d/'widths.json').exists():continue
  assert p['protocol']==sha(d/'frozen.sha256')
  taps=rows[0]['tap_count']
  assert taps in (233,257)
  if 'layers' in p:
   assert len(p['layers'])==len(set(p['layers']))==taps
   assert '3.q' in p['layers'] and '3.core' in p['layers'] and '4.qkvz' in p['layers'] and '4.core' in p['layers']
  for i,r in enumerate(rows):
   assert r['graph'] and r['verify_width']==len(r['cand'])==r['k']+1
   L=r['n'];assert r['output']==r['top'][:L] and r['cand'][1:L]==r['output'][:-1]
   assert L==r['verify_width'] or r['cand'][L]!=r['top'][L-1]
   assert r['tap_count']==taps
   assert r['positions']==list(range(p['position'],p['position']+r['verify_width']))
   for j,win in enumerate(r['top']):
    margin=r['scores'][j][0]-r['scores'][j][1]
    assert margin==r['margin'][j] and (r['ties'][j]>1)==(margin==0)
    assert not margin or win==r['top2'][j][0]
   aud.append([d.name,p['key'],p['source'],p['generated'],r['label'],r['verify_width'],L,sum(n>1 for n in r['ties'][:L]),sum(a!=b[0]for a,b in zip(r['top'][:L],r['top2'][:L])),r['tap_count']])
  for z in p['measurements']:
   j2=z['j']
   if j2==-1:
    assert z['label']=='suffix'
    j2,=[i for i,r in enumerate(rows)if r['label']=='suffix']
   u,v=rows[z['i']],rows[j2];m=z['common']
   assert m>0 and u['cand'][:m]==v['cand'][:m]
   assert z['top_equal']==(u['top'][:m]==v['top'][:m])
   assert (z['logits']['ne']==0)==(z['logits']['max']==0)
   if z['label'] in ('suffix','repeat'):
    assert not z['logits']['ne'] and not z['first'] and all(z['same'].values())
   frow=z['stats'].get(z['first'],{}).get('row',0)
   j0=next((i for i in range(m) if u['top'][i]!=v['top'][i]),None)
   for j in sorted({0,frow}|({j0}if j0 is not None else set())):
    seq.append(dict(run=d.name,key=p['key'],source=p['source'],generated=p['generated'],kind=z['label'],prefix=p['prefix'],width1=u['verify_width'],width2=v['verify_width'],absolute=p['position']+j,common=m,row=j,first_diff_tap=z['first'],first_diff_row=frow if z['first']else None,first_different_argmax=j0,
        arg1=u['top'][j],arg2=v['top'][j],top2_1=u['top2'][j],top2_2=v['top2'][j],scores1=u['scores'][j],scores2=v['scores'][j],margin1=u['margin'][j],margin2=v['margin'][j],ties1=u['ties'][j],ties2=v['ties'][j],n1=u['n'],n2=v['n'],same_output=u['output']==v['output'],same_after=z['same'],ring0=p['ring0'],ring1=u['ring'],ring2=v['ring'],sha=sha(f)))
   common.append((d.name,z['label'],z['logits']['ne']>0,not z['top_equal'],u['output']!=v['output']))
 cnt=collections.Counter(t[0] for t in common)
 for d,n in cnt.items():assert len(rd(Path(d)/'widths.json'))==n
 with (out/'width_top2.csv').open('w') as w:
  c=csv.DictWriter(w,list(seq[0]));c.writeheader();c.writerows(seq)
 with (out/'check_branches.csv').open('w') as w:
  c=csv.writer(w);c.writerow('run key method generated variant width emitted ties argmax_not_first_top2 taps'.split());c.writerows(aud)
 with (out/'logit_counts.csv').open('w')as w:
  c=csv.writer(w);c.writerow('run label pairs scores_different argmax_different'.split())
  for run,label in sorted(set(t[:2]for t in common)):
   a=[t for t in common if t[:2]==(run,label)]
   c.writerow([run,label,len(a),sum(t[2]for t in a),sum(t[3]for t in a)])
 print(len(aud),'verified branches',len(common),'paired tests')
if __name__=='__main__':main(Path(sys.argv[1]))
