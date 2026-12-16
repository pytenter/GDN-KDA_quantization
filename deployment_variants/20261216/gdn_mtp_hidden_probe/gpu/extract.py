import json,hashlib,re
from pathlib import Path
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def put(f,x):Path(f).write_text(json.dumps(x,ensure_ascii=False))
root=Path("old/results/scan-32")
p=Path('links');p.mkdir(exist_ok=True)
tokens=read("models/Qwen3.5-9B/tokenizer.json")
tok={v:k for k,v in tokens['model']['vocab'].items()}
for a in tokens['added_tokens']:tok[a['id']]=a['content']
rows={}
for case in read('cases.json'):
 key=case['key'];name=key+'.json'
 f=root/'prefixes'/name;h=Path('previous/results')/case['source_split']/'history'/name
 assert sha(f)==read(root/'receipts'/name)['prefix_sha256'] and sha(h)==case['old_history_sha256']
 hist=read(h);lookup={r['hash']:r for r in read(f)}
 for x in case['samples']:
    s=x['prefix_sha256'];r=lookup[s];pos=x['position']
    past=[v for v in hist if v['position']<pos]
    assert past[-1]['position']+len(past[-1]['output'])==pos
    c=next(v for v in r['rows'] if v['k']==15)['candidates']
    a=[v['accepted'] for v in past[-8:]]
    history=[u for v in past[-40:] for u in v['output']]
    assert history[-1]==c[0]
    def features(j):
        t=c[j];s=tok.get(t,'').replace('Ġ',' ').replace('Ċ','\n').replace('ĉ','\t')
        pre=history+c[1:j]
        return [t%16,len(s),int(s.strip().isdecimal()),int(s.startswith(' ')),int('\n' in s),int(not s.strip()),int(bool(re.match('^[^\\w\\s]+$',s))),int(s.strip() in 'def if else return for in range break try except print int float str class let const void new var'.split()),int(pre[-1]==t),pre[-64:].count(t),int(any(pre[u:u+2]==[pre[-1],t] for u in range(len(pre)-1))),int(t in c[:j])]
    rows[s]=dict(key=key,old=sha(f),prev=[a[-1],sum(a)/len(a),len(a)],token=[features(j) for j in range(1,16)],raw=r)
put(p/'records.json',rows)
put(p/'checks.json',dict(tokenizer=sha('models/Qwen3.5-9B/tokenizer.json'),plan=sha(root/'plan.json'),manifest=read(root/'manifest.json'),records=sha(p/'records.json')))
