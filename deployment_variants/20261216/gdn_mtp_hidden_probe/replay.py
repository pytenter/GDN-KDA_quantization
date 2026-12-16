from metrics import *
from evaluate import paired
def ledger(g,r):
 a=test(g,r);h=data(g,r);keep=np.isin(h['id'],paper()['id']);h=view(h,keep)
 i=h['id'];m=h['m'];j=np.searchsorted(i,a['i']);ok=m<15
 assert np.array_equal(i[j],a['i']) and np.array_equal(m[j],a['m']) and len(j)==ok.sum()
 p=lambda s:a['out_'+s];th=a['th']
 def ins(x):
  z=np.zeros(len(i),int);z[j]=x;return z
 rec=a['rec'];pred=p('H5');rg=pred[:,-3:]
 rec8=np.where(a['legal'],rg,-np.inf).argmax(1)+1
 choices={'R4':h['p0A'],'R5':ins(rec*(take(a['pred'],rec)>th[:,0])),'R6':ins(rec*(p('H2')[:,1]>=th[:,1])),'R7':ins(rec*(pred[:,1]>=th[:,2])),'R8':ins(rec8*(pred[:,0]>=th[:,3])),'R9':ins(choose(rg,a['legal'])),'R11':h['p0G']}
 return h,choices
def oneclock(g,r,sc):
 h,policy=ledger(g,r)
 i=h['id'];m=h['m'];step=h['stage'];eligible=np.isin(step,scopes[sc]);n0=len(i);zero=np.zeros(n0)
 out={}
 for tag,key in zip(['R0','R1','R2','R3'],['V3','forced','noearly','static']):
  out[tag]=(h[key+'__k'],h[key+'__y'],h[key+'__sec'],zero,zero)
 for tag,v in policy.items():
  act=v*eligible;y=h['orig_y']+take(h['dn'],act);sec=h['orig_sec']+take(h['dt'],act)+h['fee']*eligible
  out[tag]=(m+np.r_[0,DS][act],y,sec,act,eligible.astype(float))
  if sc=='both' and tag=='R4':assert np.allclose(sec,h['M5__sec'])
 ko=oracle(n[i],fitclock(r)[i],np.ones_like(n[i],bool))+1
 out['R12']=(ko,pick(n[i],ko),pick(valclock(r)[i],ko),zero,zero)
 return [dict(id=i,rep=np.full(n0,r),m=m,stage=step,rho=h['rho'],orig_y=h['orig_y'],orig_sec=h['orig_sec'],best=h['p0G']*eligible,dt=h['dt'],gain=h['truth']),{tag:dict(k=k,y=y,sec=s,act=act.astype(int),calls=nc) for tag,(k,y,s,act,nc) in out.items()}]
def runs():
 budgets=[];out=[];pairedrows=[];details=[];sens=[];meas=lines(O/'cost_stats.csv');alloc=lines(O/'cost_alignment.csv')
 for g in glist:
  def us(part,key='wall_us'):
   return float(next(v[key] for v in meas if v['group']==g and v['depth']=='all' and v['part']==part and (v['kind']=='matched')==(part in ('linear','mlp'))))
  observed=us('linear');full=max(observed,us('full'),0)
  costs=dict(zero=0,projection=us('project'),observed=observed,deployed=full,conservative=max(us('linear','wall_us_p95'),us('full','wall_us_p95'),2*full))
  for sc in scopes:
   logs=[oneclock(g,r,sc) for r in range(3)]
   c=cat([s[0] for s in logs]);base={tag:cat([s[1][tag] for s in logs]) for tag in logs[0][1]}
   i=c['id'];m=c['m'];b='R3' if g=='speed8' else 'R2';v3=base['R0'];m5=base['R4']
   rate0=lambda x:rate(x['y'],x['sec'])
   # Preserve both anchor comparisons. Use the faster frozen alternative on this panel for the cost margin also.
   anchor=max(['R0','R1','R2','R3'],key=lambda k:rate0(base[k]))
   refs={k:rate0(v) for k,v in base.items()}
   testpair=paired(i)
   for tag,q in base.items():
    hidden=tag in ('R7','R8','R9');call=q['calls'];act=q['act'];sel=act>0;use=c['best']>0
    gain=take(c['gain'],act);best=take(c['gain'],c['best']);nonzero=np.maximum(0,gain);z=L[i]>=8;cnt=call.sum()
    compare=tag in ('R4','R5','R6','R7','R8','R9','R11')
    if hidden:
     def margin(tag):return 1e6*(q['y'].sum()/refs[tag]-q['sec'].sum())/cnt
     budgets.append(dict(group=g,scope=sc,policy=tag,calls=cnt/3,allocated_max=max(int(r['allocated']) for r in alloc if r['group']==g),peak_max=max(int(r['added_peak']) for r in alloc if r['group']==g),parameters_per_output=78,action_parameters={'R7':78,'R8':312,'R9':234}[tag],measured_linear_parameters=780,measured_mlp_parameters=1418,pca_coefficients=131072,part_linear=next(v['wall_us'] for v in meas if v['group']==g and v['depth']=='all' and v['kind']=='component' and v['part']=='linear'),part_mlp=next(v['wall_us'] for v in meas if v['group']==g and v['depth']=='all' and v['kind']=='component' and v['part']=='mlp'),**{'us_'+k:v for k,v in costs.items()},**{'part_'+k:us(k) for k in ['read_d','read_t','copy','normalize','project','concat','scalar','full','graph']},vsV3_us=margin('R0'),vsStrong_us=margin(b),vsBestFrozen_us=margin(anchor),vsM5_us=margin('R4'),zero=refs[tag],real=rate(q['y'],q['sec']+call*full/1e6)))
     if sc=='both':
      for us0 in np.arange(0,1551,10):
       sens.append(dict(group=g,policy=tag,us=us0,tps=rate(q['y'],q['sec']+call*us0/1e6),V3=refs['R0'],M5=refs['R4'],strong=refs[b]))
    for kind,us0 in (costs.items() if hidden else [('frozen',0)]):
     s=q['sec']+call*us0/1e6;y=q['y'];v=rate(y,s)
     res=dict(group=g,scope=sc,policy=tag,cost=kind,cost_us=us0,n=len(i)//3,prompts=len(set(K[i])),tps=v,vsV3=(v/refs['R0']-1)*100,vsM5=(v/refs['R4']-1)*100,strong=b,vsStrong=(v/refs[b]-1)*100,fastestFrozen=anchor,vsFastestFrozen=(v/refs[anchor]-1)*100,closed=100*(v-refs['R4'])/(refs['R11']-refs['R4']),tokens=y.sum()/3,seconds=s.sum()/3,keep8=np.mean(q['k'][z]>=8),keep12=mean(q['k'][L[i]>=12]>=12),extra=(y-c['orig_y']).sum()/3,k=q['k'].mean())
     if compare:res.update(actions=sel.sum()/3,calls=cnt/3,frequency=sel.mean(),add=(q['k']-m).mean(),added_when_selected=mean((q['k']-m)[sel]),tp=mean(use[sel]),recall=mean(sel[use]),profit=mean(gain[sel]>0),wrong_ms=take(c['dt'],act)[sel&(gain<=0)].sum()*1000/3,recovered=nonzero.sum()/3,missed=(best-nonzero).sum()/3,net=(y-c['orig_y']-c['rho']*(s-c['orig_sec'])).sum()/3)
     for r in range(3):
      w=c['rep']==r;res['clock'+str(r)]=rate(y[w],s[w])
     if sc=='both' and (kind in ('deployed','observed','zero','frozen')):
      for j in range(len(i)):details.append(dict(group=g,id=i[j],prompt=K[i[j]],hash=A['prefix'][i[j]],rep=c['rep'][j],m=m[j],stage=c['stage'][j],policy=tag,cost=kind,k=q['k'][j],N=y[j],sec=s[j],invoked=call[j]))
     if hidden and kind=='deployed' and sc=='both':
      for ref in ('R4',b):
       pairedrows.append(dict(group=g,policy=tag,ref=ref,**testpair(dict(y=y,sec=s),base[ref])))
     out.append(res)
 holm(pairedrows)
 for name,z in [('table5',out),('table6',budgets),('speed_tests',pairedrows),('sensitivity',sens),('actions.csv.gz',details)]:write(O/(name if name.endswith('.gz') else name+'.csv'),z)
if __name__=='__main__':runs()
