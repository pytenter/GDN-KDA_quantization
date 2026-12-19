"""Prepare public metadata and private 32-prompt exposure subset. Never opens dataset shards."""
import os,json,hashlib,array,csv,sys,ast,subprocess,itertools
from pathlib import Path
R=Path(os.environ['ROOT']);REF=Path(os.environ['PUBW']);w=Path(os.environ['RUN']);out=Path(os.environ['OUT'])
def load(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def table(p,rows):
 with open(p,'w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def H(b):return hashlib.sha256(b).hexdigest()
def repos():
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REF).decode().strip()==os.environ['REF']
 sources=[
 ('20261207/pro6000_sglang_reference/kda','measure state_adapter kda_target_split ling_sidecar','装载、状态、MLA 参考','去除 SM120 和批处理假设','T1'),
 ('20261205/kda_direct_speedbench','run_direct collect summarize','4090 计时与收据参考','重新冻结输入与上限','T1-T3'),
 ('20261205/dual_4090_long_decode','benchmark fast_verify check_verify check_kda_replay forced_replay spec_adapter','索引与回放参考','排除量化及稀疏逻辑','T1'),
 ('20261205/kda_nextn_rift','target_mla spec_adapter','Ling 接口参考','排除 RIFT','T1'),
 ('20261218/gdn_mtp_p0_20261218_1055','numeric align_attention coherent strict independent probe_gate panel_check','核验规则参考','不移植 GDN 算子','T1'),
 ('20261212/gdn_mtp_depth_scan','entry check_depth','流式采样参考','KDA','T1-T3'),
 ('20261212/gdn_mtp_paired_replay','prepare replay summarize','快照参考','KDA 有效槽','T4-T5'),
 ('20261213/gdn_mtp_cost_aware_extended/next','cross_prefix replay_checks graph_costs scan_analysis','统计对照','独立复算','T4-T6'),
 ('20261217/gdn_mtp_component_selection_20261217_2025/src','paired_deep fork_live online3 live actions','图切换与同前缀参考','禁用自适应控制器','T1-T6')]
 rows=[]
 for d,files,mode,reason,test in sources:
  for name in files.split():
   p=REF/'deployment_variants'/d/(name+'.py')
   if not p.exists():
    a=list((REF/'deployment_variants'/d.split('/')[0]).rglob(name+'.py'))
    if not a: print('absent',p.name);continue
    p=a[0]
   b=p.read_bytes()
   rows.append(dict(source=str(p.relative_to(REF)),functions='|'.join(n.name for n in ast.parse(b).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))),source_sha256=H(b),reuse=mode,loaded_path='',loaded_sha256='',reason=reason,test=test))
 p=Path(os.environ['GRP']);sha=H(p.read_bytes());assert sha=='31379ed3f6a565b050aa953be77c6186209235786eb40980507e3308df8505c1'
 rows.append(dict(source=str(p.relative_to(R)),functions='install',source_sha256=sha,reuse='分组 MLA 源码与宽度核查',loaded_path='',loaded_sha256='',reason='DEPTH=4',test='T1'))
 table(out/'reuse_map.csv',rows)
def main():
 repos()
 sel='gdn_mtp_component_selection_20261217_2025'
 meta=REF/'results'/sel
 low=load(REF/'results/gdn_mtp_utility_v3/final_20261216/prompts.json');high=load(meta/'folds.json')
 train=list(csv.DictReader((meta/'training.csv').open()));assert len(train)==128
 trids={r['prompt_id'] for r in train};trhash={r['text_sha256'] for r in train}
 combos=[('speed8','low',[89,96,99,82,93,85,87,95]),('speed8','high',[1,17,8,30,21,6,31,12]),('speed32','low',[96,104,107,98,93,92,103,110]),('speed32','high',[2,18,10,26,21,5,25,11])]
 panel=[];payload={}
 for ent,folder in [('low','gdn_mtp_utility_v3/panel'),('high',sel+'/in1')]:
  root=R/'run'/folder
  src=load(root/'new-test.json');assert src['revision']=='fa4e669bee2a4393c56aa8ed05a7c667897f9590'
  by={x['key']:x for x in src['prompts']}; seq=load(root/'input-tokens.json')
  for g,e,nums in combos:
   if e!=ent:continue
   for j,n in enumerate(nums):
    key=f'v3-{g}-{n:03d}' if e=='low' else f'he-{g}-{n:02d}'
    if e=='low':ident,h=low[key]['id'],low[key]['sha'];assert 80<=low[key]['idx']<=111
    else:ident,h=high[key]['prompt_id'],high[key]['input_sha256'];assert by[key]['task']=='open_books'
    z=by[key];t=seq[key]['input_ids']
    assert ident==z['prompt_id'] and h==z['input_sha256']==H(array.array('I',t).tobytes()) and ident not in trids and z['text_sha256'] not in trhash
    payload[key]=dict(qwen_ids=t,raw_sha=z['text_sha256'])
    panel.append(dict(key=key,group=g,entropy=e,fold=j//2,order=j,prompt_id=ident,text_sha256=z['text_sha256'],qwen_sha256=h))
 for field in ['key','prompt_id','text_sha256','qwen_sha256']:assert len(set(r[field] for r in panel))==32
 assert len(panel)==32
 jobs=[]
 for f in range(4):
  subset=sorted([v for v in panel if v['fold']==f],key=lambda x:(x['order'],x['group'],x['entropy']))
  blocks=['A0','A1','N3','B']
  for b in blocks[f:]+blocks[:f]:
   for j,p in enumerate(subset):
    rot=(8*f+j)%15
    for m in ([b] if b!='B' else ['B%02d'%(1+(i+rot)%15) for i in range(15)]):
     jobs.append(dict(key=p['key'],fold=f,method=m,block=b))
 rows=[dict(job_id=f"{x['key']}-{x['method']}-r{rep}",seq=i+(rep-1)*576,repeat=rep,**x) for rep,arr in [(1,jobs),(2,reversed(jobs))] for i,x in enumerate(arr)]
 assert len(rows)==len(set(v['job_id'] for v in rows))==1152
 a=w/'frozen'
 save(w/'private/selected.json',payload);table(a/'panel.csv',panel);table(a/'online.csv',rows)
 save(a/'protocol.json',dict(dataset=src['revision'],max_new_tokens=4096,thinking=False,ignore_eos=False,top_k=1,temperature=0,seed=1,ring=32,TP=1,batch=1,k=list(range(1,16)),anchors=[0,32,64,128,256,512,1024,2048],bootstrap_seed=20261218,bootstrap=10000,source='attachment only, reconstructed four folds',panel_sha=H((a/'panel.csv').read_bytes()),queue_sha=H((a/'online.csv').read_bytes())))
 print(len(panel),len(rows))
if __name__=='__main__':main()
