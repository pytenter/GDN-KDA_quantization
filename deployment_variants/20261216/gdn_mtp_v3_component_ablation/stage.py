from base import *
import shutil
gd=u/'gpu';target=gd/'src';target.mkdir(parents=True,exist_ok=True)
v=root/'run/gdn_mtp_utility_v3'
for f in list((v/'src').glob('*.py'))+list((src/'gpu').glob('*.py')):shutil.copyfile(f,target/f.name)
def patch(name,pairs):
 dest=target/name;code=dest.read_text()
 for old,new in pairs:
  assert code.count(old)==1,(name,old)
  code=code.replace(old,new)
 compile(code,str(dest),'exec');dest.write_text(code)
patch('dispatch3.py',[
 ("for kind in list(dict.fromkeys(['v2','svip-opt','dloop','dloop-full','a1','a2']+list(self.spec['v3'][group]))):","from live import Live\n            for kind in self.spec['methods'][group]:\n                if kind.startswith('fixed'):continue"),
 ("if custom:\n","if kind in self.spec['live'][group]:ms=self.spec['live'][group][kind]['schedule']\n                if custom:\n"),
 ("(Online if custom else OnlineRule)","(Online if custom else Live)")])
patch('v3_segments.py',[
 ('for k,l in observations:',"""from p1_kernel import current
            self.p_only={r:self._graph(lambda:current(self,r)) for r in range(M-1)}
            for k,l in observations:""")])
patch('online3.py',[
 ("runtime_factory=lambda apply,*_:control.update(apply=apply)", "runtime_factory=lambda apply,run,ext:control.update(apply=apply,extend=ext)"),
 ('ev("feature",lambda:segments.observe(left,m))',"""if kind=='lean':
            assert m==left+1
            ev('feature',lambda:segments.p_only[left].replay())
        else:ev("feature",lambda:segments.observe(left,m))"""),
 ('(group,left,m) not in checked_features','(group,left,m,kind) not in checked_features'),
 ('torch.testing.assert_close(actual,truth,atol=3e-5,rtol=4e-5)',"""if kind=='lean':actual,truth=actual[:,:1],truth[:,:1]
            torch.testing.assert_close(actual,truth,atol=3e-5,rtol=4e-5)"""),
 ('checked_features.add((group,left,m))','checked_features.add((group,left,m,kind))'),
 ('    Scheduler.get_internal_state=status',"""    Scheduler.get_internal_state=status
    if os.getenv('ABL_MODE')=='fork':
        from fork_live import attach
        attach(eagle,torch,root,control,forward,seeds,last_depth,config['methods'])"""),
 ('ignore_eos=False','ignore_eos=os.getenv("ABL_MODE")=="stress"'),
 ('natural_stop=True','natural_stop=os.getenv("ABL_MODE")!="stress"'),
 ("['fixed1','force1','fixed2','force2','v2','a1','a2']+list(cfg['v3'][g])","['fixed1','force1','fixed2','force2']+ms"),
 ("return ms\n    methods=", "return ['v3'] if os.getenv('ABL_MODE')=='fork' else ms\n    methods="),
 ('for method in methods_in(g):','for method in (cfg["methods"][g] if os.getenv("ABL_MODE")=="fork" else methods_in(g)):'),
 ('root/"panel/new-test.json"', 'Path(os.environ["ABL_PANEL"])/"new-test.json"'),
 ("root/'panel/tasks.json'", "Path(os.environ['ABL_PANEL'])/'tasks.json'"),
 ('root/"panel/tasks.json"', 'Path(os.environ["ABL_PANEL"])/"tasks.json"'),
 ('read(root/("input-tokens.json" if args.suite in ("qualify","diagnose") else "panel/input-tokens.json"))','read(root/"input-tokens.json" if args.suite in ("qualify","diagnose") else Path(os.environ["ABL_PANEL"])/"input-tokens.json")'),
 ('result=request(engine,rid,ids,cap)',"""result=request(engine,rid,ids,cap)
    if os.getenv('ABL_MODE')=='stress':assert result['output_tokens']==cap""")])
# Isolated old dev-only cases for smoke / engineering checks, never for confirmation
pilot=gd/'pilot';pilot.mkdir(exist_ok=True)
plan=read(v/'panel/new-test.json');plan['prompts']=[x for x in plan['prompts'] if x['role']=='dev' and x['index']<4]
alltok=read(v/'panel/input-tokens.json');js(pilot/'new-test.json',plan)
js(pilot/'input-tokens.json',{x['key']:alltok[x['key']] for x in plan['prompts']})
js(pilot/'tasks.json',{f'{d}-{r}':dict(device=d,rep=r,mode='dev',keys=[x['key'] for x in plan['prompts'] if x['index']%2==d]) for d in [0,1] for r in range(3)})
for d in ('gpu.sh','analyze.py','check_panel.py'):shutil.copyfile(src/'gpu'/d,gd/d)
js(gd/'code.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.glob('*.py')})
