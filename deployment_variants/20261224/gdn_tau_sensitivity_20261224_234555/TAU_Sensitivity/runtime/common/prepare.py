"""Pinned input parsing utilities. Use only with matching cached datasets."""
import argparse, collections, csv, gzip, hashlib, io, json, os
from pathlib import Path

SOURCES={
  'MT':('question.jsonl','lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl','119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7',80),
  'GSM':('test.jsonl','openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl','3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14',1319),
  'HE':('HumanEval.jsonl.gz','openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz','b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef',164)
}
MODELS=['9B','4B']
from tau9_spec import METHODS as SD
ARMS=['ar']+SD
BASE='3d469c2c649abcedf51f02c653e73924dfcc5873'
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
    check(not fetch,'only cached inputs are allowed')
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
