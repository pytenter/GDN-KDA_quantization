from common import *
import shutil
src=X/'src'
for name,h in read(R/'sources.json').items():
 p=R/'src'/name;assert sha(p.read_bytes())==h
 shutil.copyfile(p,src/name)
def mod(p,a,b):
 p=src/p;s=p.read_text();assert s.count(a)==1,a;p.write_text(s.replace(a,b))
def patch(a,b):mod('online3.py',a,b)
mod('live.py',"if kind.startswith('svip-')","if kind=='topgate' or kind.startswith('svip-')")
mod('live.py',"  if self.mode.startswith('svip-')","  if self.mode=='topgate':return torch.where(s[0,-1,0]<self.bound,m,-1 if m<14 else 15)\n  if self.mode.startswith('svip-')")
mod('reference.py',"    if name.startswith('svip-'):", """    if name=='topgate':
        bound=c['bounds'][g][name]
        return (m if p[-1]<bound else (-1 if m<14 else 15)),abs(p[-1]-bound),[],[]
    if name.startswith('svip-'):""")
patch("small=kind in ('lean','late'","small=kind in ('topgate','lean','late'")
patch("if os.getenv('ABL_MODE') in ('fork','cost','state'):","if os.getenv('ABL_MODE') in ('smoke','main','div','swap','cost','highref'):")
patch("        if control.get('force') is not None:","        if control.get('capture_tokens'):control['mr_tokens']=info.draft_token\n        if control.get('force') is not None:")
patch("    return dict(ids=out,", "    return dict(start=start,first_packet=first,end=end,ids=out,")
patch('    def methods_in(g):',"""    phase=os.environ['ABL_MODE']
    def methods_in(g):""")
patch("        return ['v3'] if os.getenv('ABL_MODE') in ('fork','cost','state') else (cfg['pilot_stress'] if os.getenv('ABL_MODE')=='stress' else cfg['pilot_main'])","""        if phase=='hi':return cfg['mr_hi']
        if phase=='gp':return [m for m in cfg['mr_qa'] if m!='ar']
        if phase=='cost':return ['v3']
        if phase=='div':return ['lean','v3']
        return cfg['mr_refs']""")
p=src/'online3.py';t=p.read_text();i=t.index('    if args.suite==\x27online\x27:',t.index('    jobs=['));j=t.index('    ring=2*',i)
t=t[:i]+'''    if args.suite=='online':
        order=lambda word:sha256(('446|'+word).encode()).digest()
        jobs=[]
        for c in sorted(cases,key=lambda x:order(phase+x['key'])):
            mm=sorted(methods_in(c['group']),key=lambda a:order(c['key']+a))
            if args.repeat:mm=mm[1:]+mm[:1]
            for method in mm:jobs.append((c,method,args.repeat))
        if phase=='smoke':cap=96
''' + t[j:]
p.write_text(t)
patch("if os.getenv(\"ABL_MODE\") in ('fork','cost','state') else methods_in(g)","if phase in ('smoke','main','cost','div','swap','highref') else methods_in(g)")
patch('    assert ids_hash(ids)==case["input_sha256"]','    assert len(ids)+4096+16<=40750 and ids_hash(ids)==case["input_sha256"]')
if (M/'fork_live.py').exists():shutil.copyfile(M/'fork_live.py',src/'fork_live.py')
for f in src.glob('*.py'):compile(f.read_text(),str(f),'exec')
store(X/'sources.json',{p.name:sha(p.read_bytes())for p in src.glob('*.py')})
# Include the frozen calibration-only 'forced' graph without adding it to timed jobs.
mod('dispatch3.py',"for kind in self.spec['methods'][group]:","for kind in dict.fromkeys(self.spec['methods'][group]+[k for r in self.spec['cpu_checks'] if r['group']==group for k in r['rules']]):")
store(X/'sources.json',{p.name:sha(p.read_bytes())for p in src.glob('*.py')})
