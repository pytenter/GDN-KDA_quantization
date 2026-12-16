from panel import *
import torch
torch.set_num_threads(1)
tags=['T1','T2','T3p1','T3p2','T3p4','T3p8','T3a8','T3a12','T3a15','T4']
def linear(x,a,cut):
 sc=scale(x[:cut]);v=np.column_stack((std(x,sc),np.ones(len(x))))
 cl=logpred(v[:cut],a['y'][:cut],a['valid'][:cut])
 rg=ridge(v[:cut],a['label'][:cut],a['legal'][:cut])
 return np.column_stack((expit(v@cl),v@rg)),dict(sc=sc,cl=cl,rg=rg,params=cl.shape[0],dim=x.shape[1])
def ml(x,a,cut,w,seed):
 torch.manual_seed(seed);sc=scale(x[:cut]);v=torch.Tensor(std(x,sc))
 y=torch.Tensor(a['y'][:cut]);z=torch.Tensor(a['label'][:cut])
 va=torch.Tensor(a['valid'][:cut]);ok=torch.Tensor(a['legal'][:cut])
 def train(y,ok,binary):
  net=torch.nn.Sequential(torch.nn.Linear(v.size(1),w),torch.nn.ReLU(),torch.nn.Linear(w,y.size(1)))
  opt=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=.05)
  for _ in range(32):
   pred=net(v[:cut]);opt.zero_grad(set_to_none=True)
   loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,y,reduction='none') if binary else (pred-y)**2
   ((loss*ok).sum()/ok.sum()).backward();opt.step()
  z=net(v).detach().numpy()
  return (expit(z) if binary else z),[p.detach().numpy() for p in net.parameters()]
 p,cl=train(y,va,True);g,rg=train(z,ok,False)
 return np.column_stack((p,g)),dict(sc=sc,cl=cl,rg=rg,params=sum(x.size for x in cl),dim=x.shape[1])
def save(path,**xs):
 with open(path,'wb') as f:pickle.dump(xs,f,protocol=4)
def threshold(score,u):
 # Decision cut selected only on the outer train questions. Units are equivalent tokens.
 grid=np.r_[np.arange(.05,.951,.025),1.01]
 return grid[np.argmax((score[:,None]>=grid).T@u)]
def run(larger=32):
 rec=readvec();folder=U/'fit'
 attrs=[];roles=[];gridrows=[]
 for g in glist:
  for f in range(4):
   p=None
   for rep in range(3):
    a,cut,base=fold(g,rep,f,rec);i=a['i']
    assert set(cv[i[cut:]])=={f}
    x,p=matrices(a,cut,rec,p,larger)
    name=f'{g}-{f}-{rep}';d=folder/name;model={};pred={}
    for key,v in x.items():
     assert np.isfinite(v).all()
     pred[key],model[key]=linear(v,a,cut)
     if key in ('H2','H5','H8','H9'):
      for w in (16,32):
       for seed in ([446,917,2026] if key in ('H5','H2') else [446]):
        lab=key+f'_ml{w}_{seed}';pred[lab],model[lab]=ml(v,a,cut,w,seed)
    pp=pred['H2'][:,0]
    # Auxiliary probe for remaining error, residual target learned only on training side.
    v=std(x['H10'],scale(x['H10'][:cut]));v=np.column_stack((v,np.ones(len(v))))
    residual=a['y'][:cut,0]-pp[:cut]
    wr=ridge(v[:cut],residual[:,None],np.ones((cut,1),bool))
    adj=(v@wr).ravel();th={}
    for key in pred:
     attrs.append(dict(name=name,method=key,dim=model[key]['dim'],params=model[key]['params'],total=sum(b.size for k0 in ('cl','rg') for b in (model[key][k0] if isinstance(model[key][k0],list) else [model[key][k0]])),n_train=cut,n_test=len(i)-cut))
    tr=slice(None,cut);u=take(a['label'],a['rec'])
    for key in ('H2','H5'):
     th[key]=threshold(pred[key][tr,1],u[tr])
     th[key+'_opp']=threshold(pred[key][tr,0],take(a['label'],np.where(a['legal'],pred[key][:,-3:],-np.inf).argmax(1)+1)[tr])
    vals=np.r_[np.arange(-.5,.521,.02),5.]
    th['M5']=vals[np.argmax((take(a['pred'],a['rec'])[tr,None]>vals).T@u[tr])]
    for tag,val in th.items():gridrows.append(dict(name=name,gate=tag,threshold=val,training=cut))
    for who in np.unique(K[i]):
     k=i[K[i]==who][0];h=int(cv[k]);roles.append(dict(name=name,key=who,role='test' if h==f else 'train',fold=h,allowed_v3_m5=(15^one(f))&~one(h),n=sum(K[i]==who),shuffle_moved=p['moved'][0],shuffle_total=p['moved'][1]))
    if rep==0:
     np.savez_compressed(str(d)+'-features.npz',**x,id=i)
     save(str(d)+'-projectors.pkl',**p)
    save(str(d)+'.pkl',base=base,models=model,residual=wr,thresholds=th,supervised=p['super'])
    test=view(a,slice(cut,None));np.savez_compressed(str(d)+'.npz',**test,**{'out_'+k:y[cut:] for k,y in pred.items()},residual=adj[cut:],th=np.tile([th['M5'],th['H2'],th['H5'],th['H5_opp']],(len(i)-cut,1)))
    print(name,len(i)-cut,cut,flush=True)
 write(O/'parameters.csv',attrs);write(O/'folds.csv',roles);write(O/'thresholds.csv',gridrows)
if __name__=='__main__':run(int(os.getenv('LARGER',32)))
