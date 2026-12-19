"""Produce a public-safe load manifest and retain private file paths only in the mirror."""
from tables import *
from collections import defaultdict
def run(mirror,src):
 hardware=[]
 sources={};buffers=[];versions={};graphs=[];exits=[]
 for d in sorted((mirror/'ops').glob('*/manifest.json')):
  p=d.parent;m=read(d);tag=p.name
  if not (p/'exit.rc').exists():continue
  rc=int((p/'exit.rc').read_text());exe=dict(launch=tag,mode=m['mode'],block=m['block'],numeric=m.get('numeric','original'),begin=m['start'],exit=rc,requests=len(list(p.glob('p2:*.json'))),log_sha=sha(p/'engine.log'))
  if (p/'source.tgz').exists():exe['source_tar_sha']=sha(p/'source.tgz')
  exits.append(exe)
  k='-'.join((exe['block'],exe['numeric']))
  if (p/'state.json').is_file():
   state=read(p/'state.json')
   for name,v in state['buffers'].items():
    buffers.append(dict(launch=tag,block=m['block'],name=name,**v,fold=state['fold_on_commit'],cache_len=state['cache_len']))
  if (p/'graphs.json').exists():
   g=read(p/'graphs.json')
   for depth,ident in g['states'].items():
    w=int(depth)+1;graphs.append(dict(launch=tag,k=depth,w=w,id=ident,split=g['splits'],kda=g['kda_captures'].get(str(w)),mla=sum(x[0]==w for x in g['grouped']),free=int(g['mem'][0])))
  if rc:continue
  if (p/'loaded.json').exists():
   x=read(p/'loaded.json')
   for module,rec in x.pop('sources').items():
    sources[module,rec['sha256']]=dict(module=module,path=module.replace('.','/')+'.py',sha256=rec['sha256'],last_seen=tag)
   hardware.append(dict(launch=tag,**x))
  argv=[x if not x.startswith('/') else ('$DRAFT' if 'draft' in x else '$TARGET') for x in m['argv']]
  versions[k]=dict({a:m[a] for a in ['torch','sglang','triton','cuda','python','gpu','uuid']},argv=argv)
 write('loaded.csv',sources.values());write('runtime_models.csv',hardware);write('T7_graphs.csv',graphs)
 write('T7_buffers.csv',buffers);write('T7_attempts.csv',exits)
 samples=[]
 if (mirror/'ops/gpu.log').exists():
  for line in (mirror/'ops/gpu.log').read_text().splitlines():
   fields=[v.strip() for v in line.split(',')]
   if len(fields)!=7:continue
   samples.append(dict(zip(['epoch','uuid','power_W','temp_C','clock_MHz','used_MiB','util_pct'],fields)))
 write('device.csv',samples)
 meta=load('reuse_map.csv');seen={x['source'] for x in meta}
 for r in meta:
  name=Path(r['source']).name
  related={'numeric.py':'numeric.py','paired_deep.py':'snapshot.py','kda_target_grouped_verify.py':'grouped.py','measure.py':'runner.py','scan_analysis.py':'oracle.py','online3.py':'worker.py','replay.py':'branches.py','run_direct.py':'runner.py'}.get(name)
  r['loaded_path']=related if related else 'reference only'
  r['loaded_sha256']=sha(src/related) if related else ''
 for (module,dig),val in sorted(sources.items()):
  if module.startswith('sglang.') and any(t in module for t in ('replayssm','triton_backend','kda_backend','kda_triton','bailing_moe','eagle_worker','verify_mla','mem_cache.memory_pool','spec_utils','adaptive_runtime_state','kernels.ops.moe.router')) and val['path'] not in seen:
   meta.append(dict(source=val['path'],functions=module,source_sha256=dig,reuse='原环境模块',loaded_path=val['path'],loaded_sha256=dig,reason='只读原版运行时，进程内适配',test='T1,T7'))
 write('reuse_map.csv',meta)
 jsonfile('manifest.json',dict(run='kda_mtp_p2_20261218_2126',local_head='661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a',reference='005f0129d32460c924d3735fe065180c101d36bb',sglang_commit='0bcd822377da7b5718e674eaf9c870d349424dd1',target='inclusionAI/Ling-3.0-tiny',draft='inclusionAI/Ling-3.0-tiny-base model.layers.24',mtp_sha='43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6',protocol=read(root/'protocol.json'),variants=versions,bootstrap_seed=20261218,bootstrap_samples=10000,code={p.name:sha(p) for p in sorted(src.iterdir()) if p.suffix in ('.py','.sh')},formally_received=sum(1 for p in (mirror/'raw').glob('*.sha'))))
if __name__=='__main__':run(Path(sys.argv[1]),Path(__file__).parent)
