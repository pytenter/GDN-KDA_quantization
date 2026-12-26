from core import *
import shutil,difflib
def patch(m):
 w=R/'deploy'/m
 pilot=Path(os.environ['PILOT'])/'deploy'/m/'src'
 s=(pilot/'online3.py').read_text()
 assert digest(s.encode())=='10ea4d8e2074b289870c8aaec1b9fb774700d82922bea208d7ea9256eb0f3afc'
 def one(a,b):
  nonlocal s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 one('from plan import write', '''assert os.environ["P01_UUID"]==os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["MOTIVATION_GPU"]==os.environ["EXT_GPU_UUID"] and os.environ["DEVICE"]=="0"
from plan import write''')
 one('    import runner\n    import torch','''    import runner
    import torch
    assert torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_properties(0)
    assert gpu.name=="NVIDIA GeForce RTX 4090" and "GPU-"+str(gpu.uuid).removeprefix("GPU-")==os.environ["P01_UUID"]''')
 one("    windows={}","""    windows={}
    shuffles=read(Path(os.environ['Q4_JOBS']))[os.environ['TASK']].get('schedules',{})
    plan_pos=defaultdict(int)""")
 one('        rules.warm()',"""        rules.warm()
        from p1_kernel import current
        segments.p_only[14]=segments._graph(lambda:current(segments,14))
        assert set(segments.graphs)=={(j,j+1,True) for j in range(14)}
        assert all((g,a,m) in rules.ready for g in ('speed8','speed32') for a in ('linearTau11','linearStatic11') for m in range(1,15))""")
 one("dict(config,methods={g:['linearTau11'] for g in config['methods']})","dict(config,methods={g:['linearTau11','linearStatic11'] for g in config['methods']})")
 one('        a=scalar(value)\n','''        a=scalar(value)
        active['raw_words'].append(a)
''')
 one('        elif method.startswith("force") and method[5:].isdigit():', '''        elif method in ('force15','linearTau11','linearStatic11','shuffled'):
            kind='linearStatic11' if method=='linearStatic11' else 'linearTau11'
            forced=method=='shuffled'
            if forced:
                if control.get('branch_k') is not None: goal=control['branch_k']
                elif active['key'].startswith('warm-'):goal=5
                else:
                    rid=active['rid']
                    active['plan_index']=plan_pos[rid]
                    goal=shuffles[rid][plan_pos[rid]]
                    plan_pos[rid]+=1
                assert 2<=goal<=15
            active['raw_words']=[]
            for m in range(1,15):
                answer=decision(group,kind,m-1,m)
                assert answer in (-1,m+1)
                if forced:
                    answer=-1 if m<goal-1 else goal
                active['actions'].append(answer)
                piece(m,m+1,True)
                if answer>0:
                    k=m+1
                    break
            else:raise AssertionError('missing final lock')
            assert active['actions'][-1]==k
            active['side_k']=k
            if method=='force15':
                for j in range(k,15):piece(j,j+1,True)
                # The extension below happens after locking. No post-lock observation enters a decision.
                for j in range(k-1,15):segments.p_only[j].replay()
                k=15
            if method=='force15' or checking:
                active['p1b']=segments.values[0,:(15 if method=='force15' else k-1),0].tolist()
        elif method.startswith("force") and method[5:].isdigit():''')
 one("    if os.getenv('ABL_MODE') in ('q4fork','q4cost'):",'''    if checking:
        from branches import attach
        attach(eagle,torch,root,control,forward,seeds,last_depth,config,guard_ring,state_hash)
    if os.getenv('ABL_MODE') in ('q4fork','q4cost'):''')
 one("48542+int(os.environ[\"DEVICE\"])","int(os.environ['P01_PORT'])")
 one("48690+int(os.environ[\"DEVICE\"])","int(os.environ['P01_ENC'])")
 one("if method not in ('ar','owo','ucbspec','ucbref') and method not in cfg['methods'][g]:continue","if method.startswith('fixed') and not any(q['group']==g and a==method for q,a,r in jobs):continue")
 one("method='ar' if args.suite=='ar' else next(m for m in methods if m in cfg['methods'][g])","method='ar' if args.suite=='ar' else next(a for q,a,r in jobs if q['group']==g)")
 one('    root=Path(os.environ["MOTIVATION_ROOT"])', '    root=Path(os.environ["MOTIVATION_ROOT"])') if '    root=Path(os.environ["MOTIVATION_ROOT"])' in s else None
 p=w/'src/online3.py'
 write(p,s);shutil.copyfile(R/'code/branches.py',p.with_name('branches.py'))
 d=''.join(difflib.unified_diff((pilot/'online3.py').read_text().splitlines(1),s.splitlines(1),fromfile='a/src/online3.py',tofile='b/src/online3.py'))
 same(R/'code/online3.patch',d.encode())
 compile(s,'online3.py','exec')
if __name__=='__main__':
 for m in MODELS:patch(m)

