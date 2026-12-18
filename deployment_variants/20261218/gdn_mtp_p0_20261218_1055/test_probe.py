import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'src'))
import strict as s
x=torch.tensor([[0.,1,1],[0,1,2.]])
y,ids,ties=s.inspect_logits(x);x.zero_()
assert ids==[1,2] and ties==[2,1] and y[0,1]==1
s.validate([8,1],[1,2],ids)
s.validate([8,2],[1],ids)
for cand,out in [([8,2],[2]),([8,1],[1]),([8,2],[1,2])]:
 try:s.validate(cand,out,ids)
 except AssertionError:pass
 else:raise AssertionError('accepted wrong prefix')
s.bank={f'{n}.{k}':torch.zeros(16,4) for n in range(32) for k in ('x','core','ba','qkv','resid','attn','mlp')}
s.bank['final_norm']=torch.zeros(16,4);s.meta={k:j for j,k in enumerate(s.bank)};s.hits=torch.full((512,),35)
s.bank['4.core'][0]=42
assert s.get(3)['3.core'].sum()==0
for v in (0,34,70):
 s.hits[2]=v
 try:s.get(3)
 except AssertionError:pass
 else:raise AssertionError('write count')
print('CPU strict argmax/tie/clone/commit/layer/stale/width tests PASS')
