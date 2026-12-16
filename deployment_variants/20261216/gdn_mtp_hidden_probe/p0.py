from evaluate import paired
from learn import *
def data(g,rep):
 h=load(R/f'pred-V3-{g}-{rep}.npz')
 i=h['id'];m=h['m'];end=np.minimum(15,m[:,None]+DS)
 ts=fitclock(rep)[i];idx=np.arange(len(i))
 tr_dt=ts[idx[:,None],end-1]-pick(ts,m)[:,None]+splits[g][m[:,None],end]
 tr=h['dn']-tr_dt*h['rho'][:,None];ok=h['legal'];use=ok.any(1)
 rec=np.where(use,np.where(ok,h['M5__pred'],-np.inf).argmax(1)+1,0)
 orig=choose(h['M5__pred'],ok);assert np.array_equal(m+np.r_[0,DS][orig],h['M5__k'])
 nz=np.where(use,np.where(ok,tr,-np.inf).argmax(1)+1,0)
 best=choose(tr,ok);op=best!=0
 acts=dict(A=orig,B=rec*op,C=rec*(take(tr,rec)>0),D=nz*(orig!=0),E=best*(orig!=0),F=np.where(orig!=0,orig,best),G=best)
 assert np.array_equal(acts['D']>0,orig>0)
 charge=h['M5__new']*fees[g][1]+h['M5__fore']
 assert (charge[~use]==0).all()
 return dict(**h,train=tr,rec=rec,fee=charge,**{'p0'+k:v for k,v in acts.items()})
def main0():
 table=[];rows=[];audit=[];ori=lines(R/'all.csv')
 for g in glist:
  strong='static' if g=='speed8' else 'noearly'
  a=[data(g,r) for r in range(3)];c=cat(a);idx=c['id'];l=L[idx];test=paired(idx)
  for label,h in [('rotate',c),('mean',data(g,3))]+[(str(j),p) for j,p in enumerate(a)]:
   nr=3 if label=='rotate' else 1
   i=h['id'];m=h['m'];s=h['stage'];u=h['p0G'];orig=h['p0A'];use=s<3
   V=rate(h['orig_y'],h['orig_sec']);M=rate(h['M5__y'],h['M5__sec']);S=rate(h[strong+'__y'],h[strong+'__sec'])
   for nm,rt in [('V3',V),('M5',M),(strong,S),('O5',rate(h['O5__y'],h['O5__sec']))]:
    if label in ('rotate','mean'):
     ref=next(r for r in ori if r['scope']=='both' and r['panel']=='V3' and r['clock']==label and r['group']==g and r['method']==nm)
     assert abs(float(ref['tps'])-rt)<1e-8
   y=h['orig_y'];t=h['orig_sec']
   def result(act):
    return dict(y=y+take(h['dn'],act),sec=t+h['fee']+take(h['dt'],act))
   base=result(orig);assert np.allclose(base['sec'],h['M5__sec'],atol=1e-12,rtol=0)
   upper=result(u);rt=rate(**dict(y=upper['y'],z=upper['sec']))
   # Choice and gate ground truth from two other clocks. Additive held-clock diagnostic uses fixed V3 rate.
   opportunity=u>0;charge=h['fee'];gains=h['dn']-V*h['dt']
   delta=take(gains,u);alive=(orig>0)&opportunity
   cnt=lambda x:x.sum()/nr
   audit.append(dict(group=g,rep=label,eligible=cnt(use),M5=cnt(orig>0),O5=cnt(h['O5__k']>m),opportunities=cnt(opportunity),intersection=cnt(alive),exact=cnt(alive&(u==orig)),O5_diff=cnt(m+np.r_[0,DS][u]!=h['O5__k']),chosen_positive=cnt(take(h['truth'],orig)>0),rho_common=V))
   for tag in 'ABCDEFG':
    z=h['p0'+tag];res=result(z);sel=z>0
    yes=opportunity&sel;tp=cnt(yes)
    pr0=tp/cnt(sel);rec=tp/cnt(opportunity);v=rate(res['y'],res['sec'])
    inc=take(gains,z)
    missed=cnt(delta[opportunity&~sel]);waste=-cnt(inc[~opportunity&sel]);length=cnt((delta-inc)[yes]);payment=V*cnt(charge)
    assert abs(missed+waste+length+payment-(cnt(delta)-cnt(inc)+V*cnt(charge)))<1e-7
    assert abs(cnt(inc)-payment-(cnt(res['y'])-V*cnt(res['sec'])))<1.e-7
    record=dict(group=g,rep=label,policy=tag,tps=v,vsM5=(v/M-1)*100,vsV3=(v/V-1)*100,vsStrong=(v/S-1)*100,closed=100*(v-M)/(rt-M),precision=100*pr0,recall=100*rec,f1=200*pr0*rec/(pr0+rec),match_given_both=100*cnt(yes&(z==u))/tp,match_given_op=100*cnt(yes&(z==u))/cnt(opportunity),profitable=100*cnt(take(h['truth'],z)>0)/cnt(sel),missed=missed,wasted=waste,wrong_opportunity=missed+waste,length_loss=length,fees=payment,extension_count=cnt(sel),oracle_net_before_fees=cnt(delta),net_after_fees=cnt(inc)-payment,tokens=cnt(res['y']),seconds=cnt(res['sec']))
    if label=='rotate':
     for name,b in [('M5',base),('V3',dict(y=y,sec=t)),('strong',dict(y=h[strong+'__y'],sec=h[strong+'__sec']))]:
      record.update({name+'_'+k:v for k,v in test(res,b).items()})
    table.append(record)
   if label=='rotate':
    for j,row in enumerate(i):
     rows.append(dict(group=g,id=row,prefix=A['prefix'][row],key=K[row],fold=cv[row],rep=h['rep'][j],m=m[j],stage=s[j],L=L[row],rho=h['rho'][j],fee_us=charge[j]*1e6,d_rec=np.r_[0,DS][h['rec'][j]],**{a:np.r_[0,DS][h['p0'+a][j]] for a in 'ABCDEFG'},**{n+str(d):h[n][j,p] for n in ('M5__pred','train','truth','dt','dn') for p,d in enumerate(DS) if h['legal'][j,p]}))
  print(g,audit[-5])
 write(O/'table1.csv',table);write(O/'p0_checks.csv',audit);write(O/'p0_cases.csv.gz',rows)
 text=['# P0　追加机会与长度解耦','','按原始 V3 严格前缀回放，每档 64 题，三次计时留一轮换。M5 对合法非零动作始终给出推荐，D 必须保留原本追加集合。所有方案保留相同判断费用。','','|输入|组|tok/s|较 M5 %|较强基线 %|机会精度 %|机会召回 %|同时追加时长度命中 %|','|---|---|---:|---:|---:|---:|---:|---:|']
 for x in table:
  if x['rep']=='rotate':text.append('|'+x['group']+'|'+x['policy']+'|'+'|'.join(f'{x[k]:.3f}' for k in 'tps vsM5 vsStrong precision recall match_given_both'.split())+'|')
 text.extend(['','A 原 M5。B 完美机会门控，沿用 M5 最佳非零长度。C 只判断该推荐是否有利，覆盖全部可选轮次。D 保留追加集合，只改非零长度。E 在原集合上可取消。F 只救回漏掉的机会并用理想长度。G 所有合法动作的收益最大化。','动作和机会按原训练折价格与两次计时选择。表内收益正比例按留出时钟核验。净效用分解用同一长度的 V3 整体吞吐作统一折现，机会集合仍由选择端冻结。若留出时钟反转，将其保留。'])
 for x in table:
  if x['rep']=='rotate' and x['policy']=='A':text.append(f"\n{x['group']} 每次轮换平均损失，等价 token。漏机会 {x['missed']:.3f}，错追加 {x['wasted']:.3f}，长度 {x['length_loss']:.3f}，新增判断费用 {x['fees']:.3f}。")
 (O/'P0.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main0()
