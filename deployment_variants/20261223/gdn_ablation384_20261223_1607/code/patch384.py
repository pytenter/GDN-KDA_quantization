import hashlib,json,os,shutil,sys
from pathlib import Path
R=Path(os.environ['ROOT']);P=Path(os.environ['PRE'])
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def sub(f,a,b):
 s=f.read_text();assert s.count(a)==1,a; f.write_text(s.replace(a,b))
for model in (sys.argv[1:] or ['9B','4B']):
 w=R/model; src=w/'src'
 assert not (w/'out/formal0').exists() and not (w/'out/formal1').exists()
 shutil.copytree(P/'src',src,dirs_exist_ok=True)
 for path in [R/'code/checkgpu384.py',R/'plan/check_384.py',R/'plan/policy_ref.py']:shutil.copy(path,src/path.name)
 shutil.copy(P/'execute.sh',w/'execute.sh')
 if model=='9B':sub(src/'runner.py','embedding.shape[1]==2560 and embedding.data_ptr()==head.data_ptr()','embedding.shape[1]==4096 and embedding.data_ptr()!=head.data_ptr()')
 f=src/'live.py'
 sub(f,"  self.steps=[","  if self.mode=='linearStatic11':self.static=buf.new_tensor([self.q['static']])\n  self.steps=[")
 sub(f,"  if self.mode=='risk':","  if self.mode=='linearStatic11':p.copy_(self.static)\n  if self.mode=='risk':")
 sub(f,"  vals=1+p.cumsum(1)[:,m-1:]-self.cost","""  if self.mode=='linearTau11':
   # Subtract common utility at m before summation. Identical marginal price, exact zero ties.
   vals=tau40_scores(p,m)
  else:vals=1+p.cumsum(1)[:,m-1:]-self.cost""")
 with open(f,'a')as t:t.write("\ndef tau40_scores(p,m):\n return torch.nn.functional.pad((p[:,m:]-0.4).cumsum(1),(1,0))\n")
 sub(src/'reference.py',"    if name in ('c4','c4no'):","    if name=='linearStatic11':s=np.asarray(q['static'])\n    if name in ('c4','c4no'):")
 sub(src/'reference.py',"    k=m+int(np.argmax(val));","    if name=='linearTau11':val=np.r_[0.,np.cumsum(s[m:]-.4)]\n    k=m+int(np.argmax(val));")
 f=src/'online3.py'
 s=f.read_text()
 s=s[:s.index('        assert segments.carry.shape==')]+'        spec=None\n'+s[s.index('        if mode=="qualify" or checking:'):]
 f.write_text(s)
 sub(f,"            test_scores(torch,segments,config,rules,root)","            test_scores(torch,segments,config,rules,root)\n            from checkgpu384 import verify as verify384\n            verify384(segments,rules,config,root)")
 sub(f,'            exp,gap,_,_=ref(config,group,kind,m,h)',"""            exp,gap,_,_=ref(config,group,kind,m,h)
            if small:
                from checkgpu384 import refcheck
                ck=refcheck(rules.ready[group,kind,m][2],config,group,kind,m,segments.values,a)
                active.setdefault('switch_checks',[]).append(ck)""")
 sub(f,"warm=tokens[{'speed8':'v3-speed8-109','speed32':'he-speed32-28'}[g]]","warm=tokens[taskcfg['warm'][g]]")
 sub(f,'port=46342+','port=47642+');sub(f,'str(46490+','str(47790+')
 sub(f,"ref=read(Path(os.environ['LAST'])/'out'/('ar32'+os.environ['DEVICE'])/'requests'/refname)","ref=read(Path(os.environ['ABL_PANEL'])/'ref'/os.environ['DEVICE']/(key+'.json'))")
 sub(f,"    write(fn,result)","""    assert all(r['graph'] and 1<=r['k']<=15 and r['draft_graph_steps']==r['k']-1 for r in rows)
    result['job_id']=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']]['job_ids'][key+':'+method]
    result['run_id']=Path(os.environ['ABL_PANEL']).parent.name
    write(fn,result)""")
 for file in src.glob('*.py'):compile(file.read_bytes(),str(file),'exec')
 inputs=[*src.glob('*.py'),*w.glob('*.json'),*w.glob('ref/*/*.json'),w/'execute.sh',*w.glob('plans/*.json'),R/'checks'/(model+'.sha256'),R/'plan/jobs_384.csv',R/'static_curves.json']
 payload=''.join(sha(f)+'  '+str(f.relative_to(R))+'\n' for f in sorted(inputs))
 (w/'checksums').write_text(payload)
 for p in (w/'plans').glob('*.json'):p.with_suffix('.sha').write_text(hashlib.sha256((payload+sha(p)+R.name).encode()).hexdigest())
 print(model,len(inputs),sha(w/'checksums'))
