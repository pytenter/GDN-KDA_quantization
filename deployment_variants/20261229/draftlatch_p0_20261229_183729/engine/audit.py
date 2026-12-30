from design import *
import re
def identity(root,m,g,stage,ar,env,t):
    lab=tag(stage,g,ar);w=root/'deploy'/m;d=w/'out'/lab
    assert env['routing']==PHYSICAL and t['device']==PHYSICAL[m]
    assert all(j['gpu']==PHYSICAL[m] and j['shard']==g for j in t['meta'].values())
    g=PHYSICAL[m]
    a=rd(d/'manifest.json')
    assert a['gpu_uuid']==env['devices'][g] and a['gpu']=='NVIDIA GeForce RTX 4090' and a['sglang']=='0.5.19'
    assert a['code_sha256']==env['models'][m]['code']==sha(w/'src/online3.py') and a['model']==env['models'][m]['model']
    assert a['schedule']==lab and a['cap']==limit(stage) and a['natural_stop'] and a['seed']==1 and a['kmax']==15
    assert a['protocol']==h(raw({lab:t})) and a['methods']==t['methods'] and a['executions']==t['jobs']
    assert a['controller']==sha(d/'controller.json') and rd(w/'frozen.json')==rd(d/'controller.json')
    assert a['p0']==dict(fix='aligned2',stage=mode(stage,ar),device=g)
    args=a['argv']
    assert '--disable-cuda-graph' not in args and '--disable-radix-cache' in args
    v=rd(d/'physical.json')
    assert v['buffers']['temporal']['dtype']=='torch.float32' and v['state_kv_dtype']=='torch.bfloat16' and v['ring_length']==a['ring']==32
    assert rd(d/'complete.json')==dict(suite='ar' if ar else 'online',passed=True,requests=len(t['jobs']))
    if ar:
        assert '--speculative-algorithm' not in args
        return
    for flag,val in [('algorithm','NEXTN'),('num-steps','15'),('num-draft-tokens','16'),('eagle-topk','1')]:
        assert str(args[args.index('--speculative-'+flag)+1])==val
    assert rd(d/'mtp_check.json')==env['models'][m]['mtp'][g]
    c=rd(d/'captures.json');x=rd(d/'graphs.json');p=rd(d/'target-path.json')
    assert c['target']==x['target_split_count']==x['draft_extend_split_count']==p['split_count']==32
    assert x['real_and_graph_batch']==1 and x['target_widths']==x['draft_extend_widths']==c['widths']==c['extend']==list(range(2,17))
    assert p['route']=='grouped' and p['partial_dtype']=='torch.float32'
    assert rd(d/'draft_kv.json')['dtype']=='torch.bfloat16' and rd(d/'action-parity.json')['passed']
    if stage=='qual':
        assert rd(d/'eager-graph.json')['pass_all'] and rd(d/'numeric.json')['tie']==[0,1,0]
        assert rd(d/'switches.json')['exhaustive']==480 and rd(d/'p12_checks.json')['comparisons']==2*2*15*69

def check_rounds(x,seq,stage,a,writer=None):
    n=len(x['ids']);cur=1;seen=[]
    assert x['rounds']==len(seq)==x['verify_count']-x['non_emitting_rounds'] and x['non_emitting_rounds']>=0
    assert x['accepted']==sum(t['accepted'] for t in seq)
    assert x['proposed']==sum(t['k'] for t in seq)
    assert x['decisions']==sum(len(t['decisions']) for t in seq)
    assert x['proposed']-len(seq)==x['draft_steps']==x['graph_steps']
    counts=collections.Counter()
    forced=re.fullmatch(r'(lock|feat|device|read|trace)(3|5|8|12)',a)
    for i,r in enumerate(seq):
        k,l=r['k'],r['accepted'];inc=r['after']-cur
        assert r['method']==a and r['group']==x['group'] and r['before']==cur and r['graph']
        assert r['verify_width']==k+1 and 0<=l<=k<=15 and k>=1 and 0<inc<=l+1 and (inc==l+1 or r['after']==n)
        assert sum(r['bursts'])==r['draft_graph_steps']==k-1 and r['wall_ns']>0 and r['sync_ns']>=0
        ms,act=r['decisions'],r['actions']
        if a.startswith('fixed'):assert k==int(a[5:]) and not act and not ms
        elif a=='force15':assert k==15 and not act and not ms and len(r['c14'])==14
        else:
            assert act==[-1]*(len(act)-1)+[k]
            if a in ('linno','jointNo'):assert len(act)==min(k,14)
            else:assert len(act)==k-1
            if forced:assert k==int(forced.group(2))
            if a.startswith('cap'):assert k<=int(a[3:])
            if a in ('eq7','raw2','single104','refit1','joint1') and k==15:assert ms==list(range(1,14))
            else:assert ms==list(range(1,len(act)+1))
        if stage=='qual':
            z=x['input_tokens']+cur-1
            assert r['verify_positions']==list(range(z,z+k+1)) and r['candidates'][0]==x['ids'][cur-1]
            prefix=next((j for j,(u,v) in enumerate(zip(r['candidates'][1:],r['argmax'])) if u!=v),k)
            assert prefix==l and r['raw_emitted']==r['argmax'][:l+1] and r['raw_emitted'][:inc]==x['ids'][cur:cur+inc]
        if stage in ('profile','cost'):
            chain=r['dl_chain']
            assert len(chain)==k+1 and chain[0]==x['ids'][cur-1]
            assert chain[1:1+min(l,inc)]==x['ids'][cur:cur+min(l,inc)]
        else:chain=None
        if stage=='profile':
            for part in ('last_feature','last_predict'):
                [event]=[e for e in r['timeline'] if e['stage']==part]
                val=event['end_ms']-event['start_ms']
                assert val>=0
                counts[part]+=1000*val
            for key,ns in zip(('host_feat','host_pred','host_wait'),r['host_ns'],strict=True):
                counts[key]+=ns/1000
        for threshold in (8,12,15):
            if k>=threshold:
                counts['ge'+str(threshold)]+=1
                counts['out'+str(threshold)]+=inc
            counts['tail'+str(threshold)]+=max(0,min(l,inc)-threshold+1)
        counts['forced_cap']+=int(r.get('forced_cap',False))
        counts['sync_us']+=r['sync_ns']/1000
        counts['switch_us']+=r['switch_ns']/1000
        seen.append((cur,k,l,inc,chain))
        if writer:writer.writerow([x['job_id'],i,cur,k,l,inc,len(ms),int(r.get('forced_cap',False)),r['sync_ns'],r['switch_ns'],r['wall_ns']])
        cur+=inc
    assert cur==n
    return counts,h(raw(seen))

FIELDS='ge8 ge12 ge15 out8 out12 out15 tail8 tail12 tail15 forced_cap sync_us switch_us last_feature last_predict host_feat host_pred host_wait'.split()
def check(root,m,g,stage,ar,env,t,partial=False,writer=None):
    lab=tag(stage,g,ar);w=root/'deploy'/m;d=w/'out'/lab
    if list(d.glob('*.divergence.json')):raise RuntimeError('AR divergence, preserve '+str(d))
    assert sha(w/'plans'/(lab+'.json'))==h(raw({lab:t}))
    files={p.name for p in (d/'requests').glob('*.json')}
    assert files=={rid(*j) for j in t['jobs'][:len(files)]},('out of order or extra request',lab)
    if not partial:
        assert len(files)==len(t['jobs'])
        identity(root,m,g,stage,ar,env,t)
    if not files:return []
    tokens=rd(w/'input-tokens.json');out=[];hashes={};protocol=sha(root/'protocol.json');plan=h(raw({lab:t}))
    for key,a,r in t['jobs'][:len(files)]:
        f=rid(key,a,r);j=t['meta'][key+':'+a+':'+str(r)]
        x=rd(d/'requests'/f)
        z=x if ar else rd(w/'out'/ref(stage,g)/'requests'/rid(key,'ar'))
        assert x['assignment']==j and x['job_id']==j['job_id'] and x['phase']==stage and x['run_id']==root.name
        assert x['protocol']==plan and x['protocol_sha']==protocol and x['rid']==f[:-5]
        assert x['repeat']==r and x['limit']==limit(stage) and x['method']==a and x['key']==key and x['group']==band(key)
        bank=tokens[key]
        assert x['input_sha256']==z['input_sha256']==bank['input_sha256']==ih(bank['input_ids'])
        assert x['input_tokens']==len(bank['input_ids']) and x['ids']==z['ids'] and x['finish']==z['finish']
        assert x['output_sha256']==z['output_sha256']==ih(x['ids'])
        n=x['output_tokens'];stop=x['finish']['type'];pts=x['packets']
        assert n==len(x['ids']) and 1<=n<=x['limit'] and stop in ('stop','length')
        assert (n==x['limit'] if stop=='length' else x['ids'][-1] in (248044,248046))
        assert not set(x['ids'][:-1])&{248044,248046}
        assert x['first_tokens']==1 and x['decode_tokens']==n-1 and pts[0]==[1,x['first_packet']] and pts[-1][0]==n
        assert all(v[0]>u[0] and v[1]>=u[1] for u,v in zip(pts,pts[1:]))
        assert x['end']>=pts[-1][1] and x['ttft']==x['first_packet']-x['start']>0
        assert x['decode_seconds']==x['end']-x['first_packet']>0 and x['seconds']==x['end']-x['start']
        stats=collections.Counter();path=''
        if ar:
            hist=x['graph_histogram']
            assert hist.get('DECODE/1/1',0)>=n-1 and not hist.get('DECODE/1/0',0)
        else:
            rf=d/'rounds'/f
            assert sha(rf)==x['rounds_sha256']
            stats,path=check_rounds(x,rd(rf),stage,a,writer)
            if stage in ('cost','profile'):
                k=int(re.search(r'\d+$',a).group())
                assert hashes.setdefault((key,k),(path,x['verify_count']))==(path,x['verify_count']),('counterfactual mismatch',f)
            if stage in ('qual','main'):
                pair={'jointOLS':TAU,'jointNo':'linno','joint1':'single104'}.get(a,a)
                assert hashes.setdefault((key,pair),path)==path,('joint graph changed trajectory',f)
        out.append(dict(**j,arm=normal(a),decode=n-1,seconds=x['decode_seconds'],total=x['seconds'],stop=stop,
            rounds=x.get('rounds',0),verify=x.get('verify_count') or 0,proposed=x.get('proposed',0),accepted=x.get('accepted',0),
            calls=x.get('decisions',0),trajectory=path,receipt=sha(d/'requests'/f),**{k:stats[k] for k in FIELDS}))
    return out

