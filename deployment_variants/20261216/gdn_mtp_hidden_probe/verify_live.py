from audit import *
def manifest():
 paths=[]
 for tag in ['qa',read(I/'tags.json')['capture'],read(I/'tags.json')['cost']]:
  root=I/tag
  q=read(root/'manifest.json');h=read(root/'physical.json');a=read(root/'graphs.json');s=read(root/'target-path.json')
  assert h['buffers']['temporal']==dict(shape=[24,2,32,128,128],dtype='torch.float32',bytes=100663296)
  assert q['gpu_uuid']==archive_gpu() and q['ring']==32 and q['gpu']=='NVIDIA GeForce RTX 4090'
  assert s['route']=='grouped' and s['split_count']==32 and s['partial_dtype']=='torch.float32'
  assert a['draft_extend_split_count']==a['target_split_count']==32 and a['real_and_graph_batch']==1
  assert a['target_widths']==a['draft_extend_widths']==list(range(2,17))
  fp={'qa':'plain.py','qb':'deep_probe.py'}.get(tag,'cost_probe.py')
  assert q['code_sha256']==sha(S/'gpu'/fp)
  assert q['paired_sha256']==sha(S/'gpu'/('paired_shadow.py' if fp=='cost_probe.py' else 'paired_deep.py'))
  files={p:sha(root/p) for p in ('manifest.json','physical.json','target-path.json','graphs.json','complete.json','plan.json')}
  if paths:assert paths[0]['manifest']['argv']==q['argv']
  paths.append(dict(manifest=q,tag=tag,files=files))
 dump(O/'execution.json',paths)
if __name__=='__main__':manifest()
