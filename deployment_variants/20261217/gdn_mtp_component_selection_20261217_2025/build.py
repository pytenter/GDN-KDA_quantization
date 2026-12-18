from collect_build import *
def switches(s):
 shutil.copyfile(N/'actions.py',s/'actions.py')
 patch(s/'live.py','  if not self.steps:',"""  from actions import switch,act
  flags=switch(self.mode)
  if flags is not None:return act(m,k,flags)
  if not self.steps:""")
 patch(s/'reference.py','    jump=2 if name',"""    if name.startswith(('lean','linear')) and name[-2:] in ('01','10','11'):
        if k==m:return m+int(name[-2] if m==1 else name[-1]) if m<15 else 15
        return k if k==m+1 else -1
    jump=2 if name""")
 patch(s/'online3.py','small=kind in (\'topgate\',','small=(kind.startswith(("lean","linear")) or kind in (\'topgate\',')
 patch(s/'online3.py',"'linno','c4','c4no','risk') and","'linno','c4','c4no','risk')) and")
 patch(s/'online3.py','            from checkgpu import test_scores','            from actions import verify as verify_switches\n            write(root/"switches.json",verify_switches(segments._graph))\n            from checkgpu import test_scores')
 patch(s/'online3.py',"['force'+str(k) for k in range(1,16)]+ms","['force'+str(k) for k in range(1,16)]+['fixed'+str(k) for k in range(1,16)]+ms")
 patch(s/'online3.py',"if phase=='qualify' else cfg['methods'][g]", "if phase in ('qualify','ar') else cfg['methods'][g]")
 patch(s/'fork_live.py',"folder.parent/'old.json'","folder/'old.json'")
 patch(s/'fork_live.py',"methods=cfg['pilot_main']","methods=cfg['methods'][read(folder/'tasks.json')[epoch0]['band']]".replace("epoch0","os.environ['TASK']"))
 patch(s/'fork_live.py',",('svip-min2',max(2,stop)),('svip-min3',max(3,stop))","")
 patch(s/'fork_live.py',"for method in ['lean','svip-tuned','svip-plus','svip-min2','svip-min3','noadd']:","for method in [x for x in methods if not x.startswith('fixed')]:")
def assembly(d,final=False):
 base(d)
 for f in ['old.json','input-tokens.json','new-test.json','folds.json']:shutil.copyfile(W/f,d/f)
 shutil.copyfile(B/'tasks.json',d/'tasks.json')
 c=config()
 switches(d/'src')
 if not final:
  for g in bands:c['methods'][g]=[x for x in c['methods'][g] if x not in ('dv','specpp')]
 else:
  from paper_build import paper
  paper(d,c)
  from stream_patch import stream
  stream(d/"src/online3.py")
 save(d/'config.json',c)
 for f in (d/'src').glob('*.py'):compile(f.read_bytes(),str(f),'exec')
if __name__=='__main__':
 d=B/sys.argv[1]
 assembly(d,len(sys.argv)>2)
 seal(d)
