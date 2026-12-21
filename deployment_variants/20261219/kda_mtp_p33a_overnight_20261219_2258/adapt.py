from pathlib import Path
def edit(name,steps):
 f=Path('src/'+name+'.py');s=f.read_text()
 for a,b in steps:
  assert s.count(a)==1,(name,a)
  s=s.replace(a,b)
 f.write_text(s)
edit('controller',[
 ('  self.eagle=eagle','  self.eagle=eagle\n  import hidden33\n  hidden33.install(self,eagle.EagleDraftWorker)'),
 ('  self.seg=s=Captures','  import hidden33\n  hidden33.enter(self,w)\n  self.seg=s=Captures'),
 ('lambda:None,keep_hidden=False,depth=15).capture()','lambda:self.last_m,keep_hidden=hidden33.align,depth=15).capture()\n  hidden33.leave(self)'),
 ('    s.stage(m,m+1)\n    if tr:', '''    s.stage(m,m+1)
    if m==1 and self.sampling:
     import hidden33
     hidden33.lock(self)
    if tr:''')])
edit('worker',[
 (' import grouped',' import grouped,hidden33,ledger'),
 ("  online.routes={m:route(m) for m in ('P2','DF0','OF1','Joint')}",'''  from joint_check import METHODS
  online.routes={m:route(m) for m in METHODS}'''),
 ("  current['w']=w","  current['w']=w\n  hidden33.keep(online,result,w)"),
 ('   online.prefill(key,label)', '''   if mode=='closed':
    method=tag.split('-')[0]
    online.want_t=hidden33.use_t(method)
    if online.routes[method][1]:
     from decision import bind
     bind(online,key)
   else:online.want_t=True
   online.prefill(key,label)'''),
 ('   try:return native(worker,b,*a,**kw)','''   try:
    pre=native(worker,b,*a,**kw)
    if ledger.align:
     online.source.update(logit=pre.logits_output.next_token_logits[-1].clone(),id=int(pre.next_token_ids.flatten()[-1]))
    return pre'''),
 ('  if tag==\'prefillwarm\':', '''  if tag=='prefillwarm': '''),
 ])
edit('runner',[(" opts=flags(assets,39871)", """ meta=[r for r in meta if r['group']=='speed32']
 inputs={r['key']:inputs[r['key']] for r in meta}
 assert len(inputs)==16
 opts=flags(assets,39871)""")])
edit('short',[
 ("  on.pick=set(on.plan[key]['positions'])","""  import ledger
  on.vec=[]
  on.pick=set(on.plan[key]['positions']) if ledger.replay else set()
  on.pick={p for p in on.pick if len(on.ref)-p>4}"""),
 (" if (tag in ('smoke','cup') and i in (0,4,13)) or (tag not in ('smoke','cup') and pos in on.pick):", """ import ledger
 name=ledger.block()+'-'+key+'-'+str(pos)
 if (tag=='smoke' and (i in (0,4,13) or (ledger.align and i<=2))) or (tag!='smoke' and pos in on.pick and not ledger.sealed('replay',name,True)):"""),
 (" on.arm_id='A';on.forced=None;on.preset=3;", """ on.want_t=True;on.sampling=ledger.collect or ledger.align
 on.arm_id='A';on.forced=None;on.preset=3;"""),
 (" on.preset=None\n if tag==", """ on.preset=None;on.sampling=False
 if ledger.collect and (pos+int(out.accept_lens[0])>=len(on.ref) or pos+int(out.accept_lens[0])>=4096):
  torch.save(torch.stack(on.vec).cpu(),dest/(key+'.pt'))
 if tag=="""),
 (' seed=on.seed.clone()',""" import ledger,hidden33
 seed=on.seed.clone();tsrc=on.tbuf.clone();orig_source=getattr(on,'source',None)"""),
 ('  snap.restore()\n  item=',"""  snap.restore()
  on.tbuf.copy_(tsrc);on.source=orig_source
  on.sampling=audit_before=kind=='check' and (ledger.align or preset in (2,3))
  on.want_t=ledger.align or hidden33.use_t(choice or '')
  item="""),
 ("  on.preset=None;on.adaptive=None;on.arm_id=", """  if audit_before:
   row.update(feature_sha=digest(*on.before_feature))
   if ledger.align:row.update(alignment=out.p2['hidden'])
  elif audit and choice and '_' in choice:
   from inference33 import cpu_audit
   row['head_error']=cpu_audit(on,choice,tsrc,row)
  on.sampling=False
  on.preset=None;on.adaptive=None;on.arm_id="""),
 ("  snap.restore();snap.check();on.seed=seed;", "  snap.restore();snap.check();on.seed=seed;on.tbuf.copy_(tsrc);on.source=orig_source;on.want_t=True;on.sampling=False;"),
 ("  put(dest/f'{tag}-{key}-{pos}.json',z)", """  put(dest/f'{tag}-{key}-{pos}.json',z)
 if tag=='opt' and ledger.replay:
  ledger.seal('replay',ledger.block()+'-'+key+'-'+str(pos),z)""")])
edit('joint_check',[
 ("METHODS=('P2','DF0','OF1','Joint')", """METHODS=['P2','P3','DF0','OF1']+[b+'_'+m for b in ['LC','LD','MC','MD'] for m in 'C0 H1 H2 H3 H4 H5'.split()]"""),
 (" if name in ('OF1','Joint'):"," if name=='OF1' or ('_' in name and name in METHODS):"),
 (" ms=([1] if name=='DF0' or (name=='Joint' and k==1) else [2] if name=='OF1' else [1,2])",""" if '_' in name:
  thr=bank[meta[key]['fold']]['cost']['32K']['q3']
  import struct
  thr=struct.unpack('f',struct.pack('f',thr))[0]
  assert gate=='O' and k in (2,3) and len(obs)==2 and len(values)==1 and 0<=values[0]<=1 and actions==[[2,int(values[0]>thr),k]] and k==2+int(values[0]>thr)
  return []
 ms=[1] if name=='DF0' else [2]""")])
