from jobs4 import *
import platform
m=Path(os.environ['M'])
hf={x['rfilename']:x for x in rd('hf.json')['siblings']}
mp={x['Path']:x for x in rd('files.json')['Data']['Files']}
model={}
for p in sorted(m.iterdir()):
 if not p.is_file():continue
 size=p.stat().st_size;d=mp[p.name];h=hf[p.name]
 assert d['Size']==size==h['size']
 if 'lfs' in h:assert h['lfs']['sha256']==d['Sha256']
 else:assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+p.read_bytes()).hexdigest()==h['blobId']
 if p.suffix!='.safetensors':assert sha(p)==d['Sha256']
 model[p.name]=dict(sha256=d['Sha256'],bytes=size,revision=d['Revision'])
conf=rd(m/'config.json')['text_config']
keys='hidden_size num_hidden_layers num_attention_heads num_key_value_heads linear_num_key_heads linear_num_value_heads linear_key_head_dim linear_value_head_dim head_dim tie_word_embeddings full_attention_interval vocab_size eos_token_id'.split()
v=Path(os.environ['V'])/'runtime/python/sglang'
sources={str(p.relative_to(v)):sha(p) for p in v.rglob('*.py') if p.name in ('qwen3_5_mtp.py','qwen3_5.py','eagle_worker_v2.py','eagle_worker_common.py','spec_utils.py','triton_backend.py','verify_mla.py','gdn_replayssm_spec_decode.py')}
obj=dict(id='Qwen/Qwen3.5-4B',revision=rd('hf.json')['sha'],files=model,config={k:conf[k] for k in keys if k in conf},layers=conf['layer_types'],runtime=sources,python=platform.python_version())
print(obj['config'],len(model))
dump('fingerprint4.json',obj)
