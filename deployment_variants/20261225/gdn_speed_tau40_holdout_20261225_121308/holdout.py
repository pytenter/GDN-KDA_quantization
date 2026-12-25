"""All source processing stays local. Only 64 selected questions are tokenized."""
from plan import *
import array, re, sys
HOLD='0916e3875e0a503d93b1fede019c0db33af143429f9ba3334f85b346a704b10c'
COUNTS={'speed8':395,'speed32':413}
ORIG='gdn_mtp_v3_multiref_20261216_2140'
INV='gdn_mtp_v3_gpu_pilot_20261216'
PAR={'speed8':'gdn_replay_motivation_20261211','speed32':'gdn_draft_budget_ablation_20261206'}
FIELDS=('question_id','source_id','text_sha256','input_sha256')
def idhash(ids):
    a=array.array('I',ids);need(a.itemsize==4,'uint32')
    if sys.byteorder!='little':a.byteswap()
    return sha(a.tobytes())
def identity(x):return {str(x[k]) for k in FIELDS}
def groups(pool):
    n=len(pool);s=0
    for j in range(4):
        t=s+n//4+(j<n%4);yield pool[s:t];s=t
def oldtag(q):return sha(('446|'+q).encode())
def rebuild(p):
    inv=csvread(p);out=[]
    for g in COUNTS:
        a=[x for x in inv if x['group']==g and x['category']=='high_entropy' and x['in_band']==x['ok']=='True']
        need(len(a)==COUNTS[g]+32,'not the original inventory.csv')
        a.sort(key=lambda x:(int(x['n']),oldtag(x['question_id'])))
        used={x['question_id'] for q in groups(a) for x in sorted(q,key=lambda x:oldtag('high'+x['question_id']))[:8]}
        out.extend(x for x in a if x['question_id'] not in used)
    return (json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
def getpool(base):
    h=Path(os.environ.get('HOLDOUT',base/ORIG/'private/untouched.json'))
    if h.is_file():b=h.read_bytes()
    else:
        need('HOLDOUT' not in os.environ,'HOLDOUT not found')
        b=rebuild(Path(os.environ.get('INVENTORY',base/INV/'inventory.csv')))
    need(sha(b)==HOLD==rd(PACK/'data/partition.json')['holdout']==rd(PACK/'data/future.json')['hash'],'unverified holdout archive')
    xs=json.loads(b)
    need(Counter(x['group']for x in xs)==COUNTS,'wrong holdout size')
    return xs
def extra(base,prev,root):
    # Only metadata from prior panels is inspected. Never consume a result, timing or output as a covariate.
    history=set((PACK/'data/history.txt').read_text().splitlines())
    proofs=[];seen=set()
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in FIELDS+('prompt_id','src_id','fingerprint','prompt_hash','question_hash','input_hash') and isinstance(v,(str,int)) and str(v):
                    history.add(str(v))
                elif isinstance(v,(list,dict)) and k not in ('ids','input_ids','output_ids','output','turns','archived_manifest'):walk(v)
        elif isinstance(x,list):
            for t in x:
                if isinstance(t,(dict,list)):walk(t)
    def include(p,tok=False):
        p=p.resolve()
        if p in seen or not p.is_file() or p.is_relative_to(root):return
        seen.add(p)
        if p.suffix=='.csv':walk(csvread(p))
        elif tok:
            z=rd(p)
            for v in z.values():
                if isinstance(v,dict) and 'input_ids' in v:history.add(idhash(v['input_ids']))
            walk(z)
        else:walk(rd(p))
        proofs.append([p.name,digest(p)])
    for m in MODELS:
        w=prev/'deploy/P2'/m
        include(w/'new-test.json');include(w/'input-tokens.json',True)
    for pattern in ('*/selection.csv','*/*/selection.csv','*/panel.csv','*/panel/new-test.json','*/public/formal/folds.json',
                    '*/private/selected.json','*/deploy/*/new-test.json','*/deploy/P2/*/new-test.json','*/private/panel.json','*/panel/folds.json'):
        for p in sorted(base.glob(pattern)):
            if p.parts[len(base.parts)].lower().startswith(('gdn','qwen','speed','tau','kda','ling')):include(p)
    if os.getenv('EXTRA_EXPOSURE'):
        p=Path(os.environ['EXTRA_EXPOSURE']);lines=[l.strip()for l in p.read_text().splitlines()if l.strip() and not l.startswith('#')]
        need(all(0<len(x)<=512 and '\t' not in x for x in lines),'one identifier per line')
        history.update(lines);proofs.append(['supplement',digest(p)])
    return history,proofs
def choose(xs,history):
    chosen={};table=[];seen=set();counts=Counter();eligible=defaultdict(list)
    for x in xs:
        g=x['group']
        need(g in COUNTS and x['task']=='open_books' and x['category']=='high_entropy' and x['ok']==x['in_band']=='True','unexpected cohort')
        need(all(x.get(k) for k in FIELDS) and all(re.fullmatch('[0-9a-f]{64}',x[k])for k in FIELDS[2:]),'holdout fields')
        keys=identity(x)
        need(seen.isdisjoint(keys),'duplicate question, text, source or tokenization in the sealed set')
        seen.update(keys)
        if keys&history:counts[g+'-exposed']+=1
        elif not (0<int(x['n'])<=36638):counts[g+'-capacity']+=1
        else:eligible[g].append(x)
    for d,g in BANDS.items():
        a=sorted(eligible[g],key=lambda x:(int(x['n']),order('length|'+x['question_id'])))
        need(len(a)>=32,'insufficient unexposed inputs in '+g)
        counts[g+'-eligible']=len(a)
        for h,q in enumerate(groups(a)):
            rows=sorted(q,key=lambda x:order('select|'+g+'|'+x['question_id']))[:8]
            for j,x in enumerate(rows):
                row=slot(d,h*8+j);k=row['unit'];chosen[k]=x
                table.append(dict(**row,length=str(x['n']),fingerprint=x['input_sha256']))
    need(len(chosen)==64 and len(table)==64,'selection')
    return chosen,table,dict(counts)
def encoder(base):
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    meta=Path(os.environ.get('TOKENIZER_DIR',base/'gdn_query_state_reader_20261213T0556Z/model-meta'))
    templ=rd(meta/'tokenizer_config.json')['chat_template']
    ref=rd(PACK/'data/partition.json')
    need(sha(templ.encode())==ref['template'] and digest(meta/'tokenizer.json')==ref['tokenizer'],'use the original SPEED tokenizer/template')
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    def fail(e):raise ValueError(e)
    env.globals['raise_exception']=fail
    render=env.from_string(templ)
    tok=Tokenizer.from_file(str(meta/'tokenizer.json'))
    def encode(text):
        msg=render.render(messages=[dict(role='user',content=text)],add_generation_prompt=True,enable_thinking=False)
        return tok.encode(msg,add_special_tokens=False).ids
    return encode
def validate_bank(chosen,bank):
    need(set(bank)==set(chosen) and len(bank)==64,'exactly 64 inputs')
    for k,x in chosen.items():
        v=bank[k];ids=v['input_ids']
        need(v['input_sha256']==idhash(ids)==x['input_sha256'] and len(ids)==int(x['n']) and band(k)==x['group'],'input replay failed '+k)
        need(all(type(t)==int and 0<=t<248320 for t in ids),'invalid token')
def tokenize(base,chosen):
    result={};src={}
    if os.getenv('SPEED_TOKENS'):
        p=Path(os.environ['SPEED_TOKENS']);b=rd(p);src['tokens']=digest(p)
        for k,x in chosen.items():
            v=b.get(x['question_id'],b.get(x['input_sha256']))
            need(v is not None,'missing archived token sequence for '+k)
            ids=v if isinstance(v,list) else v['input_ids']
            result[k]=dict(input_ids=ids,input_sha256=idhash(ids))
    else:
        deps=Path(os.environ.get('SPEED_DEPS',base/'gdn_mtp_v3_component_ablation_20261216/deps'))
        if deps.is_dir():sys.path.insert(0,str(deps))
        import pyarrow.parquet as pq
        encode=encoder(base)
        archive=base/'gdn_mtp_utility_v3/panel/inventory.json'
        for g in COUNTS:
            p=Path(os.environ.get(g.upper()+'_PARQUET',base/PAR[g]/'inputs'/('throughput_'+g[5:]+'k.parquet')))
            src[g]=digest(p)
            if archive.exists():need(rd(archive)[g]['parquet_sha']==src[g],'parquet provenance '+g)
            want={x['question_id']:k for k,x in chosen.items() if x['group']==g}
            for r in pq.read_table(str(p),columns=['question_id','turns','category'],filters=[('question_id','in',list(want))]).to_pylist():
                k=want[r['question_id']];x=chosen[k]
                need(k not in result and r['category']==x['category'] and len(r['turns'])==1,'question identity')
                text=r['turns'][0];need(sha(text.encode())==x['text_sha256'],'source text '+k)
                ids=encode(text);result[k]=dict(input_ids=ids,input_sha256=idhash(ids))
    validate_bank(chosen,result)
    return result,src
