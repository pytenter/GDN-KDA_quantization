from pathlib import Path
import os, hashlib,json
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
src=Path('src'); a=Path(os.environ['A']); o=Path(os.environ['O'])
assert sha(Path('config.json'))==sha(o/'config.json')=='0ed9f44a08621bc20a589ca5521244a780679d89506c2ef98cec6459ffe522d1'
proof=json.load(open(a/'plans/confirmSpec0.sources'))
for nm,h in proof['hashes'].items():
 if nm.startswith('src/'):assert sha(Path(nm))==h,nm
c=json.load(open('config.json')); old=json.load(open(a/'release4/binding.json'))
assert old['base']==sha(Path('config.json'))
tags={}
for g in ['speed8','speed32']:
 model=c['live'][g]['linear11']
 def hh(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert c['cap']==15 and c['bounds'][g]['svip-tuned']==0.8623298687114018
 assert model['feature']=='F1b' and not model['steps'] and model['schedule']==list(range(1,15))
 assert all(x in c['methods'][g] for x in ('linear11','svip-tuned'))
 assert hh(model['heads'])==old['bands'][g]['M1'] and hh(model['total'])==old['bands'][g]['M1_charge']
 tags[g]=dict(heads=hh(model['heads']),prices=hh(model['total']),feature=model['feature'],price_vector=model['total']['1'],svip=c['bounds'][g]['svip-tuned'],schedule=model['schedule'])
Path('binding32.json').write_text(json.dumps(tags,indent=2))
p=src/'online3.py';s=p.read_text()
def patch(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
patch('pending=[4096,2048,1024,256]','pending=[4096,2048,1024,512,256]\n    packets=[]')
patch('''        if first is None and meta["completion_tokens"]:
            first=perf_counter()
            n0=meta["completion_tokens"]
        if pending and meta["completion_tokens"]>=pending[-1]:
            milestones[str(pending.pop())]=(meta["completion_tokens"],perf_counter())''','''        now=perf_counter()
        nq=meta["completion_tokens"]
        if first is None and nq:
            first=now
            n0=nq
        if nq and (not packets or nq!=packets[-1][0]):
            packets.append((nq,now))
        while pending and nq>=pending[-1]:
            milestones[str(pending.pop())]=(nq,now)''')
patch('return dict(milestones=milestones,start=', 'return dict(packets=packets,milestones=milestones,start=')
patch('if mode=="qualify" and not active["key"].startswith("warm-") and (group,left,m,kind) not in checked_features:', 'if checking and not active["key"].startswith("warm-") and (group,left,m,kind) not in checked_features:')
patch('            native=logits_metrics(segments.logits[left:m])','''            native=logits_metrics(segments.logits[left:m])
            assert segments.logits.shape[-1]==248320
            if svip:
                ent=vocab_entropy(segments.logits[left:m])
                torch.testing.assert_close(ent,segments.values[0,left:m,4],atol=3e-5,rtol=4e-5)
                active['svip_checked']=True''')
patch("            exp,gap,_,_=ref(config,group,kind,m,h)", """            exp,gap,_,_=ref(config,group,kind,m,h)
            if svip:
                exp0=m if h[m-1,4]>config['bounds'][group][kind] else (-1 if m<14 else 15)
                assert exp0==exp""")
patch("        assert old['protocol']==os.environ['AUDIT_HASH']", """        assert (old['key'],old['rid'],old['limit'],old['repeat'])==(key,rid,int(os.environ['Q4_LIMIT']),rep)
        assert old['protocol']==os.environ['AUDIT_HASH']""")
patch("            warm=tokens[next(q['key'] for q in cases if q['group']==g)]","""            warm=tokens[{'speed8':'v3-speed8-109','speed32':'he-speed32-28'}[g]]""")
patch('    write(fn,result)\n    print("EARLY_ONLINE"', '''    if os.environ['ABL_MODE']=='m1formal':
        refname=f"early:{g}:{key}:ar:0.json"
        ref=read(Path(os.environ['ABL_PANEL'])/'out'/('ar32'+os.environ['DEVICE'])/'requests'/refname)
        if result["ids"]!=ref["ids"] or result["finish"]!=ref["finish"] or result["input_sha256"]!=ref["input_sha256"]:
            j=next((i for i,(x,y)in enumerate(zip(result['ids'],ref['ids']))if x!=y),min(len(ref['ids']),len(result['ids'])))
            write(out/(rid+".divergence.json"),dict(first=j,attempt=result))
            raise AssertionError(('A1 mismatch',rid,j))
    write(fn,result)
    print("EARLY_ONLINE"''')
compile(s,str(p),'exec')
p.write_text(s)
print('4B binding OK',sha(p))

