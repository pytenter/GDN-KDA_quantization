"""Frozen quality inputs. No answer or test code is included in user messages."""
from design import *
import gzip
GSM='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
HE='b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef'
CODE='Complete the following Python function. Return the complete Python code only, without Markdown or explanation.\n\n'
def dataset():
    p=HERE/'data'
    assert sha(p/'test.jsonl')==GSM and sha(p/'HumanEval.jsonl.gz')==HE
    gsm=[json.loads(l) for l in (p/'test.jsonl').read_bytes().splitlines() if l.strip()]
    he=[json.loads(l) for l in gzip.decompress((p/'HumanEval.jsonl.gz').read_bytes()).splitlines() if l.strip()]
    assert len(gsm)==1319 and len(he)==164
    result={}
    for i,r in enumerate(gsm):
        assert r['question'].strip() and '#### ' in r['answer']
        result[f'GSM-{i}']=('GSM',r['question'],r)
    assert {r['task_id'] for r in he}=={f'HumanEval/{i}' for i in range(164)}
    for r in he:
        result['HE-'+r['task_id'].replace('/','_')]=('HE',CODE+r['prompt'],r)
    return result
def encode(tok,txt):
    text=tok.apply_chat_template([dict(role='user',content=txt)],add_generation_prompt=True,enable_thinking=False,tokenize=False)
    return tok.encode(text,add_special_tokens=False)
def bank(tok,m,prior):
    pinned={r['unit']:r['fingerprint'] for r in rows(HERE/'data/short_token_digests.csv') if r['model']==m and r['unit'].startswith(('GSM-','HE-'))}
    assert len(pinned)==256 and tok.eos_token_id in (248044,248046)
    manifest=[];tokens={}
    def add(u,txt):
        ids=encode(tok,txt);sig=ih(ids)
        assert ids and len(ids)+OUTPUT_LIMIT+32<=CONTEXT
        if u in pinned:
            assert pinned[u]==sig==prior[u+'-t1']['input_sha256'] and ids==prior[u+'-t1']['input_ids'],u
        tokens[u]=dict(input_ids=ids,input_sha256=sig)
        manifest.append(dict(key=u,unit=u,turn=1,role='test',group='speed8',input_sha256=sig))
    for u,(d,txt,_) in dataset().items():add(u,txt)
    assert pinned.keys()<=tokens.keys()
    for u,txt in [('probeG','What is 17 plus 19? Show one short calculation and give the answer.'),
                  ('probeH',CODE+'def twice(x: int) -> int:\n    """Return double the argument."""\n')]:add(u,txt)
    return tokens,manifest
def blocks(m,probe=False):
    data={'probeG':('GSM',),'probeH':('HE',)} if probe else dataset()
    prefix=('probe' if probe else 'quality')+m
    keys=sorted(data,key=lambda u:rank('quality|'+u))
    for role in ('A0','A1','Spec'):
        tag=prefix+role
        ar=role!='Spec'
        jobs=[]
        for i,k in enumerate(keys):
            d=data[k][0]
            fs=['ar'] if ar else ['fixed'+str(FIXED[m][d]),TAU]
            for j,method in enumerate(fs[::-1] if i%2 else fs):
                jobs.append(dict(key=k,unit=k,dataset=d,stratum=d,turn=1,model=m,gpu=DEVICE[m],stage='short',
                  backend='A' if ar else 'R',repeat=0,method=method,order=j,limit=OUTPUT_LIMIT,tag=tag,job_id=f'{tag}-{len(jobs)}'))
        yield dict(tag=tag,ar=prefix+'A1' if not ar else tag,model=m,gpu=DEVICE[m],stage='short',backend='A' if ar else 'R',arm=role,jobs=jobs)
def bind(root,b):
    assert b['gpu']==DEVICE[b['model']] and all(x['gpu']==b['gpu'] and x['limit']==OUTPUT_LIMIT and x['model']==b['model'] for x in b['jobs'])
    tag=b['tag'];w=root/'deploy'/b['model'];cfg=rd(w/'frozen.json')
    jobs=b['jobs'];keys=list(dict.fromkeys(x['key'] for x in jobs))
    meta={x['key']+':'+x['method']+':0':x for x in jobs}
    assert len(meta)==len(jobs)
    t=dict(device=b['gpu'],band='speed8',mode='test',rep=0,keys=keys,jobs=[[x['key'],x['method'],0] for x in jobs],
       methods=list(dict.fromkeys(x['method'] for x in jobs)),meta=meta,warm=rd(w/'warm.json'),config=h(raw(cfg)),
       protocol=sha(root/'protocol.json'))
    save(w/'plans'/(tag+'.cfg'),cfg);save(w/'plans'/(tag+'.json'),{tag:t})
    save(w/'plans'/(tag+'.sha'),(h(raw({tag:t}))+'\n').encode())
