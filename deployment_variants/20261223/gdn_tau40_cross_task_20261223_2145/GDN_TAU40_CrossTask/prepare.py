"""Build a small paired short-prompt test. Reads no SPEED-Bench inputs. Python >=3.10."""
import argparse, collections, csv, gzip, hashlib, io, json, os, urllib.request
from pathlib import Path

SOURCES={
  'MT':('question.jsonl','lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl','119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7',80),
  'GSM':('test.jsonl','openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl','3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14',1319),
  'HE':('HumanEval.jsonl.gz','openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz','b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef',164)
}
MODELS=['9B','4B']
FIXED=['fixed'+str(i) for i in range(1,9)]
SD=FIXED+['dv','specpp','svip-tuned','svip-h16','v3','linearTau11']
ARMS=['ar']+SD
BASE='25e46afb49af9af87717ec143e9a1fe70e2c0f1e'
def check(b,msg):
    if not b:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):return sha(p.read_bytes())
def validsha(s):return isinstance(s,str) and len(s)==64 and not set(s)-set('0123456789abcdef')
def tag(s):return sha(('446|'+s).encode())
def dump(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def csvbytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()
def immutable(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():check(p.read_bytes()==b,'changed existing file '+str(p))
    else:
        with p.open('xb') as f:f.write(b)
def records(task,cache,fetch):
    name,spec,expected,n=SOURCES[task]
    p=cache/name
    if not p.exists() and fetch:
        with urllib.request.urlopen('https://raw.githubusercontent.com/'+spec,timeout=60) as resp:data=resp.read(2_000_000)
        check(sha(data)==expected,'download digest mismatch '+name)
        immutable(p,data)
    check(p.exists() and filehash(p)==expected,'missing or changed source '+str(p))
    with (gzip.open if name.endswith('.gz') else open)(p,'rt',encoding='utf8') as f:
        rows=[json.loads(x) for x in f if x.strip()]
    check(len(rows)==n,'size '+task)
    for i,r in enumerate(rows):
        if task=='MT':
            key=str(r['question_id']); cat=r['category']; raw=r['turns']
            check(len(raw)==2,'turns'); messages=raw
        elif task=='GSM':
            if i<272:continue  # previously measured 256 and 16 warmup positions
            key=str(i);cat='math';raw=[r['question']];messages=list(raw)
        else:
            key=r['task_id'];cat='code';raw=[r['prompt']]
            messages=['Complete the following Python function. Return the complete Python code only, without Markdown or explanation.\n\n'+raw[0]]
        check(all(isinstance(x,str) and x.strip() for x in raw),'empty user message')
        yield dict(dataset=task,source_id=key,category=cat,unit=task+'-'+key.replace('/','_'),
                   prompt_hash=sha(dump(raw)),user_messages=messages)
def selection(cache,fetch,denied):
    bank={t:list(records(t,cache,fetch)) for t in SOURCES}
    uids={row['unit'] for pool in bank.values() for row in pool}
    check(set(denied)<=uids and all(validsha(x) for x in denied.values()),'exclusions must map candidate unit IDs to evidence SHA-256')
    chosen=[]
    for name,pool in bank.items():
        groups=collections.defaultdict(list)
        for row in pool:
            if row['unit'] not in denied:groups[row['category']].append(row)
        check(len(groups)==(8 if name=='MT' else 1),'missing stratum')
        for j,cat in enumerate(sorted(groups)):
            n=2 if name=='MT' else 32
            candidates=sorted(groups[cat],key=lambda x:tag('pick|'+x['unit']))
            check(len(candidates)>=n,'too few eligible samples '+cat)
            for i,x in enumerate(candidates[:n]):
                card=(i+j)%2
                fold=(j+2*card)%4 if name=='MT' else (i//2)%4
                chosen.append(dict(x,gpu=card,fold=fold))
    check(len(chosen)==len({x['prompt_hash'] for x in chosen})==80,'selection size or overlap')
    bins=collections.Counter((x['dataset'],x['gpu'],x['fold']) for x in chosen)
    check(len(bins)==24 and all(v==(2 if k[0]=='MT' else 4) for k,v in bins.items()),'fold balance')
    return chosen
def schedule(chosen):
    jobs=[]
    base=[0]+[(i+1)//2 if i%2 else len(SD)-i//2 for i in range(1,len(SD))]
    for g in range(2):
        seq=0
        for mnum,model in enumerate(MODELS):
            queues={}
            for task in SOURCES:
                prompts=sorted([x for x in chosen if x['gpu']==g and x['dataset']==task],
                             key=lambda x:tag('order|'+model+'|'+x['unit']))
                queues[task]=[(row,t+1) for row in prompts for t in range(len(row['user_messages']))]
                check(len(queues[task])==16,'card task balance')
            for stage in ['AR','SD']:
                for i in range(16):
                    tasks=list(SOURCES)
                    off=(g+i+mnum)%3
                    for task in tasks[off:]+tasks[:off]:
                        row,t=queues[task][i]
                        shift=(i+7*g+4*mnum+3*tasks.index(task))%len(SD)
                        arms=['ar'] if stage=='AR' else [SD[(k+shift)%len(SD)] for k in base]
                        for slot,arm in enumerate(arms,1):
                            seq+=1
                            jobs.append(dict(job_id=f'x446-{model}-g{g}-{seq:04d}',gpu=g,card_sequence=seq,
                                model=model,stage=stage,dataset=task,unit=row['unit'],turn=t,fold=row['fold'],
                                slot=slot,method=arm,max_new_tokens=1024))
    check(len(jobs)==len({j['job_id'] for j in jobs})==len({(j['model'],j['unit'],j['turn'],j['method']) for j in jobs})==2880,'coverage')
    return jobs

def build(cache,out,fetch=False,exclude=None):
    os.umask(0o077)
    denied={} if exclude is None else json.loads(exclude.read_bytes())
    picked=selection(cache,fetch,denied)
    jobs=schedule(picked)
    selected=[{k:v for k,v in r.items() if k!='user_messages'} for r in picked]
    # Only user-provided material goes to the model. No answers, test functions or canonical solutions.
    public=csvbytes(selected)
    queue=csvbytes(jobs)
    inputs=b''.join((json.dumps(dict(unit=r['unit'],user_messages=r['user_messages']),ensure_ascii=False)+'\n').encode() for r in picked)
    immutable(out/'selection.csv',public)
    immutable(out/'jobs.csv',queue)
    immutable(out/'private'/'messages.jsonl',inputs)
    immutable(out/'queue.json',dump(dict(base=BASE,seed=446,sources=SOURCES,selection_sha256=sha(public),
        jobs_sha256=sha(queue),inputs_sha256=sha(inputs),excluded_sha256=sha(dump(denied)),exclusions=len(denied),
        models=MODELS,units=80,contexts_per_model=96,physical=len(jobs),arms=ARMS)))
    print('OK | MT 16 dialogues (32 turns) + GSM 32 + HE 32 | 2 models | 15 arms | 1440 physical jobs per GPU')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fetch',action='store_true',help='Fetch missing files from the pinned canonical repositories.')
    p.add_argument('--exclude',type=Path,help='Optional JSON {unit: evidence_file_sha256} from prior access only.')
    a=p.parse_args()
    build(a.cache,a.out,a.fetch,a.exclude)
