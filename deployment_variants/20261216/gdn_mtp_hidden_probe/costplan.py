from metrics import *
def main():
 dst=U/'cost_inputs';dst.mkdir(exist_ok=True)
 cases=read(I/'cases.json');pics=lines(O/'capture.csv');raw=read(I/'links/records.json')
 assignments={};plan=[]
 for g in glist:
  for f in range(4):
   tag=g+'-'+str(f)+'-0'
   def get(s):
    with open(U/'fit'/(tag+s+'.pkl'),'rb') as z:return pickle.load(z)
   proj=get('-projectors');b=get('');mods=b['models'];a=load(U/'fit'/(tag+'.npz'))
   k='H5_ml16_446';z=mods['H5'];net=mods[k]
   assert np.array_equal(net['sc'][0],z['sc'][0])
   np.savez(dst/(tag+'.npz'),dd=proj['d'][1][:,:32].T,tt=proj['t'][1][:,:32].T,t=proj['t'][1][:,:16].T,d=proj['d'][1][:,:16].T,tm=proj['t'][0],dm=proj['d'][0],mu=z['sc'][0],std=z['sc'][1],cl=z['cl'].T,rg=z['rg'].T,thr=b['thresholds']['H5'],**{'m'+str(j):v for j,v in enumerate(net['cl'])})
   picks=[p for p in cases if p['group']==g and p['fold']==f]
   # Fixed by context coverage and depth, never by success or latency.
   p=min(picks,key=lambda x:(abs(x['archived_output_tokens']-650),x['key']))
   ids=np.where(K[a['i']]==p['key'])[0];pts={s['prefix_sha256']:s for s in p['samples']};ids=sorted(ids,key=lambda j:(a['m'][j],pts[A['prefix'][a['i'][j]]]['position']))
   sub=[]
   for j in [ids[int((j+.5)*len(ids)/4)] for j in range(4)]:
    i=a['i'][j];m=int(a['m'][j]);key=A['prefix'][i];sub.append(pts[key]);r=raw[key]['raw'];branch=next(s for s in r['rows'] if s['k']==m)
    assignments[key]=dict(model=tag,i=i,m=m,h2=a['H2'][j],truth_cache=r['snapshot'],expected=branch,linear=float(a['out_H5'][j,1]),ml=float(a['out_'+k][j,1]),rec=int(DS[a['rec'][j]-1]),threshold=float(b['thresholds']['H5']))
   plan.append(dict(p,samples=sorted(sub,key=lambda s:s['position'])))
 dump(dst/'shadow.json',assignments);dump(dst/'costplan.json',plan)
 print(len(assignments),Counter(x['m'] for x in assignments.values()))
if __name__=='__main__':main()
