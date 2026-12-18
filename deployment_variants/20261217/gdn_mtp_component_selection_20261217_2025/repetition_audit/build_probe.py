from initial import *
import shutil
C=Path(__file__).parent.resolve()
def one(s,x,y):assert s.count(x)==1,x;return s.replace(x,y)
dst=Q/sys.argv[1];dst.mkdir();src=dst/'src'
shutil.copytree(H/'src',src,ignore=shutil.ignore_patterns('__pycache__'))
for f in ['new-test.json','input-tokens.json','config.json','fit.json','folds.json','run.sh']:shutil.copyfile(H/f,dst/f)
shutil.copyfile(C/'taps.py',src/'taps.py')
def write(f,s):f.write_text(s)
keys=['he-speed32-02','he-speed8-00','he-speed8-08','he-speed8-17','he-speed8-22','he-speed32-06','he-speed32-24','he-speed32-21','he-speed32-23','he-speed32-17']
tasks={'probe':{'band':'speed32','rep':0,'device':0,'keys':keys,'mode':'test'}}
old={}
for key in keys:
 g=fold[key]['group']
 a,x=rec(g,key,'lean11');b,y=rec(g,key,'svip-plus')
 diff=first(a,b)
 common0={t['before']:t for t in x};common1={t['before']:t for t in y}
 width=next((v for v in sorted(set(common0)&set(common1)) if v<diff and common0[v]['k']!=common1[v]['k']),None)
 for m,r in [('lean11',x),('svip-plus',y)]:
  j=next(t for t in r if t['before']<diff<=t['after'])
  old[key+':'+m]=dict(first=diff,positions=list(sorted(set([v for v in [width,j['before']]if v]))),cap=diff+5)
for f,v in [('old.json',old),('tasks.json',tasks)]:write(dst/f,json.dumps(v))
f=src/'online3.py';s=f.read_text()
s=one(s,'    assert all(c[\'group\']==band for c in cases)','    assert set(c["group"] for c in cases)=={"speed8","speed32"}')
s=one(s,'        native_init(self)\n','        import taps\n        taps.init()\n        native_init(self)\n')
s=one(s,'    if phase==\'hi\':\n        jobs=[]',"""    if phase=='div':
        bykey={q['key']:q for q in cases}
        jobs=[(bykey[k],method,0) for k in taskcfg['keys'] for method in ('lean11','svip-plus')]
    if phase=='hi':
        jobs=[]""")
s=one(s,'    result=request(engine,rid,ids,cap)',"""    cap=read(Path(os.environ['ABL_PANEL'])/'old.json')[key+':'+method]['cap']
    result=request(engine,rid,ids,cap)""")
s=one(s,'else cfg[\'methods\'][g]):','else ["lean11","svip-plus"]):')
s=one(s,'        if profiling:\n            active["candidates"]','        if True:\n            active["candidates"]')
s=one(s,'        if active["key"].startswith("warm-") or not active["audit"]:',"""        if active["key"].startswith("warm-"):""")
s=one(s,'        if method=="dv":\n            if \'fork_dv\' in control:',"""        if not key.startswith('warm-'):
            record['cursor_in']=read_ring(worker,batch)
        if method=="dv":
            if 'fork_dv' in control:""")
s=one(s,'            if edge_end is not None:',"""            if not key.startswith('warm-'):
                record['cursor_out']=read_ring(worker,batch)
                n=int(out.accept_lens[0])
                record['real_ids']=out.next_token_ids.reshape(-1)[:n].tolist()
                record['argmax']=out.logits_output.next_token_logits.argmax(-1).tolist()
                record['state_sha']=state_hash(worker,batch) if record['cursor_in'][2] or len(records[req.rid])<3 else ''
            if edge_end is not None:""")
write(f,s)
f=src/'fork_live.py';s=f.read_text()
s=one(s,"assert src in cfg['mr_refs']","assert src in ('lean11','svip-plus')")
s=one(s,"prior.get('before')==len(tok)","len(tok) in prior['positions']")
s=one(s,'len(tok)+16<=4096','len(tok)+16<=4096')
s=one(s,'check and (at_div or planned[0]==8)','False')
s=s[:s.index('                if at_div:\n                    primary=')]+(C/'probe.inc').read_text()+s[s.index("                elif phase=='smoke':"):]
write(f,s)
f=src/'attention.py';s=f.read_text()
s=one(s,'            if diagnostic:\n                # The original',"""            if self.replay_verify_layer==3 and torch.cuda.is_current_stream_capturing():
                import taps
                for label,tensor in [('q',q),('k',k),('v',v),('core',o)]:taps.take('3.'+label,tensor)
            if diagnostic:
                # The original""")
write(f,s)
for f in src.glob('*.py'):compile(f.read_text(),f.name,'exec')
print(old)
