"""Supplement to the offline validation for MT turn 2; original schedule, deployment, capture, engine, time stamps and metrics stay unchanged."""
import math,os,sys,inspect,json,hashlib,struct,collections,re
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import suite as S
from suite import need,identity,load,HERE,sha,STAGES
from staging import rd
import data_cache
from functools import lru_cache
root=Path(os.environ['RUN']).resolve()
tag=sha(root/'identity.json')
site=rd(root/'site.json')
need(__debug__ and site['panel']=='fast' and sha(HERE/'SHA256SUMS')==site['package'] and sha(root/'site.json')==rd(root/'identity.json')['site'],'source seal')
need(sha(HERE/'suite.py')==rd(root/'identity.json')['coordinator'],'coordinator')
def token_hash(ids):return hashlib.sha256(struct.pack('<%dI'%len(ids),*ids)).hexdigest()
def numbers(ids):return len(ids),token_hash(ids)
@lru_cache(None)
def get_tokenizer(m):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(site['models'][m]['path'],local_files_only=True)
def turn2_lengths(got,known,old):
    if got[0]['phase']=='00_qual':return {}
    prompt={z['unit']:z for z in data_cache.records('MT',Path(os.environ['DATA_CACHE']),False)}
    dev={d['unit']:d['prompt_hash'] for d in load(HERE/'data/devs.csv') if d['dataset']=='MT'}
    saved={z['unit']:z['user_messages'] for z in map(json.loads,(root/'private/messages.jsonl').read_text().splitlines())}
    need(len(dev)==len(saved)==16 and sha(root/'private/messages.jsonl')==site['messages'],'MT message count or hash')
    for u,h in dev.items():need(prompt[u]['prompt_hash']==h and saved[u]==prompt[u]['user_messages'],'MT source')
    db={**known,**{r['job_id']:r for r in got}}
    derived={};evidence={};bound_checked=set();changed=collections.Counter();delta=[]
    for y in got:
        if y['turn']!='2':
            need(not y['mt_history'] and y['turn']=='1','unexpected turn')
            continue
        m,u,g=y['model'],y['unit'],y['gpu']
        h=db[y['mt_history']];a=db[y['ref_ar']]
        need(y['dataset']=='MT' and u in dev and h['turn']=='1' and a['turn']=='2' and a['mt_history']==h['job_id'],'turn linkage')
        for ar in (h,a):
            need(ar['unit']==u and ar['model']==m and ar['gpu']==g and ar['arm']=='ar' and ar['phase']=='07_tau' and ar['run_tag']==tag,'first or second reference')
        key=m,u,'2'
        if key not in derived:
            f=root/h['raw'];r=rd(f)
            need(sha(f)==h['receipt_sha256'] and r['job_id']==h['job_id'] and r['method']=='ar' and r['protocol_sha']==tag,'AR receipt')
            need(token_hash(r['ids'])==h['output_sha256']==r['output_sha256'] and len(r['ids'])==int(h['output_tokens']),'AR full output')
            tok=get_tokenizer(m);q1,q2=prompt[u]['user_messages']
            def encode(msg):
                return tok.apply_chat_template(msg,enable_thinking=False,add_generation_prompt=True,tokenize=True,return_dict=False)
            messages=[dict(role='user',content=q1)]
            ids1=encode(messages)
            need(numbers(ids1)==(int(h['input_tokens']),h['input_sha256']) and len(ids1)==int(old[m,u,'1']),'turn1 encoding')
            assistant=tok.decode(r['ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            messages.extend([dict(role='assistant',content=assistant),dict(role='user',content=q2)])
            ids=encode(messages)
            derived[key]=str(len(ids));evidence[key]=dict(input_ids=ids,input_sha256=token_hash(ids),history_sha256=h['output_sha256'])
        expected=evidence[key]
        f=root/y['raw'];b=f.parent.parent/'bound'/(u+'-t2.json')
        if b not in bound_checked:
            need(rd(b)==expected,'independent template or token discrepancy')
            bound_checked.add(b)
        need(sha(f)==y['receipt_sha256'],'receipt hash')
        raw=rd(f)
        need(raw['job_id']==y['job_id'] and raw['input_tokens']==int(derived[key]) and raw['input_sha256']==y['input_sha256']==a['input_sha256']==expected['input_sha256'],'turn2 encoding')
        need(raw['history_sha256']==y['history_sha256']==a['history_sha256']==expected['history_sha256'],'turn2 history')
        delta.append(int(derived[key])-int(old[key]))
        if derived[key]!=old[key]:changed[y['arm']]+=1
    n=got[0]['phase']
    need((n,len(derived),len(delta)) in (('07_tau',32,464),('09_retest',32,128)),'MT coverage')
    print('MT_REBUILT',n,'histories',len(derived),'requests',len(delta),'full_bound_files',len(bound_checked),'length_differences',dict(changed),'range',min(delta),max(delta),flush=True)
    return derived
def audit(batch,got,known,hardware,tag):
    need(len(got)==len(batch),'incomplete stage')
    first={(identity(r),r['tau']):r for r in known.values()if r['arm']=='single104'}
    lengths={(x['model'],x['unit'],x['turn']):x['input_tokens'] for x in load(HERE/'data/lengths.csv')}
    lengths.update(turn2_lengths(got,known,lengths))
    db={r['job_id']:r for r in got}
    need(len(db)==len(got),'duplicate receipt')
    for r in batch:
        j=r['job_id'];y=db[j];g=r['gpu']
        need(all(y[k]==v for k,v in r.items()),j+' key')
        need(y['uuid']==hardware[int(g)] and y['run_tag']==tag and y['audit_ok']=='1',j+' device, run or audit')
        for k in ('input_sha256','output_sha256','receipt_sha256'):
            need(re.fullmatch('[a-f0-9]{64}',y[k]),j+' missing digest')
        need(0<int(y['output_tokens'])<=int(r['cap']) and bool(y['stop']),j+' output')
        if r['phase'] not in ('00_qual','08_quality'):
            need(y['input_tokens']==lengths[r['model'],r['unit'],r['turn']],j+' dev input changed')
            t=float(y['decode_seconds']);w=float(y['seconds'])
            need(0<t<=w and math.isfinite(w) and 0<int(y['decode_tokens'])<=int(y['output_tokens']),j+' timing')
        if j!=r['ref_ar']:
            ref=known[r['ref_ar']]
            if r['phase'] in STAGES:
                need(y['decode_tokens']==ref['decode_tokens'] and y['ref_ar']==ref['job_id'],'unpaired decode')
                if (identity(r),r['tau']) in first:
                    prev=first[(identity(r),r['tau'])]
                    need(all(y[k]==prev[k] for k in ['rounds','calls','accepted','proposed','depth_hist','verifies']),j+' nonrepeatable trajectory summary') 
                else:first[(identity(r),r['tau'])]=y
            need(y['input_sha256']==ref['input_sha256'],j+' input')
            need(all(y[k]==ref[k] for k in ('output_sha256','output_tokens','stop')) and y['ids_equal']=='1',j+' aligned token check')
        if r['mt_history']:need(y['history_sha256']==known[r['mt_history']]['output_sha256'],j+' AR turn 1')
        known[j]=y
original=inspect.getsource(S.audit).rstrip()
need(inspect.getsource(audit).replace('    lengths.update(turn2_lengths(got,known,lengths))\n','').rstrip()==original,'only extend MT input oracle')
if __name__=='__main__':
    S.audit=audit
    print('MT_VALIDATOR_SHA256',sha(Path(__file__)),flush=True)
    if sys.argv[1]=='check_screen':
        from grid import BLOCKS
        import verify_points as V
        rows=load(root/'07_tau/gpu0.done.csv')+load(root/'07_tau/gpu1.done.csv')
        plan=S.qualify('07_tau',S.check())
        need(all(r['gpu']==g for g in '01' for r in load(root/f'07_tau/gpu{g}.done.csv')),'assigned card')
        audit(plan,rows,{},stamp_devices:=site['devices'],tag)
        print('07_tau audit OK',len(rows))
        # Negative control changes only an in-memory copy of a length.
        invalid=[dict(r) for r in rows]
        next(r for r in invalid if r['job_id']=='F00010')['input_tokens']='227'
        try:audit(plan,invalid,{},stamp_devices,tag)
        except ValueError as ex:need('F00010 dev input changed' in str(ex),'unexpected rejection')
        else:raise AssertionError('negative control not caught')
        print('negative control rejected')
    else:
        need(sys.argv[1] in ('resume','score'),'restricted adapter')
        import cli
        cli.main()
