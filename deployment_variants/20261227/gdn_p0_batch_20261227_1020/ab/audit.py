from design import *
import gzip

def replay_step(w,b,f,k,a):
    f=int(f or w>16)
    assert f or w+k+1<=32
    w2=a+1 if f else w+a+1
    return [w,b,f],[w2,(b+w)%32 if f else b,int(w2+2*(k+1)>32)]
def arg(q,c):
    return max(range(1,16),key=lambda d:sum(q**i for i in range(d+1))/(1+c*(d-1)))
def name(k,a):return f'early:{band(k)}:{k}:{a}:0.json'
def identity(root,b,env):
    m=b['model'];tag=b['tag'];w=root/'deploy'/m;out=w/'out'/tag;g=b['gpu']
    stage=b['stage'];backend=b['backend'];ar=backend=='A';s=backend=='S'
    cfg=rd(w/'plans'/(tag+'.cfg'))
    t=rd(w/'plans'/(tag+'.json'))[tag]
    assert h(raw(cfg))==t['config'] and t['protocol']==sha(root/'protocol.json')
    assert sha(w/'engine.sha256')==env['models'][m]['engine']
    a=rd(out/'manifest.json')
    assert a['gpu_uuid']==env['devices'][g] and a['gpu']=='NVIDIA GeForce RTX 4090' and a['sglang']=='0.5.19'
    assert a['code_sha256']==env['models'][m]['source'] and a['model']==env['models'][m]['model']
    assert a['schedule']==tag and a['cap']==cap(stage) and a['natural_stop'] and a['seed']==1
    assert a['protocol']==h(raw({tag:t})) and a['methods']==t['methods'] and a['executions']==t['jobs']
    assert a['controller']==sha(out/'controller.json') and cfg==rd(out/'controller.json')
    assert a['p0_backend']==backend and a['kmax']==15
    mode='ar' if ar else 'p1check' if stage in ('qual','hqual') else 'p1profile' if stage=='diag' else 'm1formal'
    assert a['p0']==dict(fix='aligned2',stage=mode,device=g)
    argv=a['argv'];assert '--disable-cuda-graph' not in argv and '--disable-radix-cache' in argv
    assert all(int(argv[argv.index(flag)+1])==1024 for flag in ('--chunked-prefill-size','--max-prefill-tokens'))
    assert rd(out/'complete.json')==dict(suite='ar' if ar else 'online',passed=True,requests=len(b['jobs']))
    v=rd(out/'physical.json')
    assert v['buffers']['temporal']['dtype']=='torch.float32' and v['state_kv_dtype']=='torch.bfloat16'
    if ar:
        assert '--speculative-algorithm' not in argv and '--enable-linear-replayssm' in argv and v['ring_length']==32
    else:
        assert v['snapshot']==s and v['periodic_replay']==(not s)
        assert ('--enable-linear-replayssm-spec' in argv)==(not s)
        if s:assert v['buffers']['intermediate_ssm']['dtype']=='torch.float32'
        else:assert v['ring_length']==32 and v['buffers']['replayssm_k']['bytes']>0
        for flag,val in [('algorithm','NEXTN'),('num-steps','15'),('num-draft-tokens','16'),('eagle-topk','1')]:
            assert str(argv[argv.index('--speculative-'+flag)+1])==val
        assert rd(out/'mtp_check.json')==env['models'][m]['mtp'][g]
        dispatch=rd(out/'dispatch_p0.json')
        assert dispatch['backend']==backend and dispatch['diagnostic']==(stage=='diag')
        assert all(dispatch['gdn_captures'][str(i)]>=24 for i in range(2,17))
        c=rd(out/'captures.json');x=rd(out/'graphs.json');p=rd(out/'target-path.json')
        assert c['target']==x['target_split_count']==x['draft_extend_split_count']==p['split_count']==32
        assert x['real_and_graph_batch']==1 and not x['adaptive_controller']
        assert x['target_widths']==x['draft_extend_widths']==c['widths']==c['extend']==list(range(2,17))
        assert p['route']=='grouped' and p['partial_dtype']=='torch.float32'
        assert {(j['layer'],j['query_rows']) for j in p['dispatch_shapes'] if j['kv_dtype']==j['query_dtype']=='torch.bfloat16' and j['batch']==1}=={(l,j) for l in range(3,32,4) for j in range(2,17)}
        assert rd(out/'draft_kv.json')['dtype']=='torch.bfloat16' and rd(out/'action-parity.json')['passed']
        if mode=='p1check':
            assert rd(out/'eager-graph.json')['pass_all'] and rd(out/'numeric.json')['tie']==[0,1,0]
            assert rd(out/'switches.json')['exhaustive']==480 and rd(out/'p12_checks.json')['comparisons']==2070
    return dict(tag=tag,mode=mode,backend=backend,model=m,gpu=g,
        buffers=v['buffers'],ring=None if s else v['ring_length'],dispatch=None if ar else dispatch,
        engine=a['code_sha256'],mtp=None if ar else h(raw(rd(out/'mtp_check.json'))),
        manifest=sha(out/'manifest.json'),plan=a['protocol'],controller=a['controller'],
        peak_MiB=rd(out/'memory.json')['peak_mib'] if (out/'memory.json').exists() else None)

def check(root,b,env,freeze,writer=None,partial=False):
    tag=b['tag'];m=b['model'];w=root/'deploy'/m;out=w/'out'/tag
    stage=b['stage'];qual=stage in ('qual','hqual');diag=stage=='diag'
    backend=b['backend'];ar=backend=='A'
    assert not list(out.glob('*.divergence.json'))
    if not partial:proof=identity(root,b,env)
    else:proof={}
    plan=sha(w/'plans'/(tag+'.json'));protocol=sha(root/'protocol.json')
    fs={p.name for p in (out/'requests').glob('*.json')}
    assert fs=={name(x['key'],x['method']) for x in b['jobs'][:len(fs)]}
    assert partial or len(fs)==len(b['jobs'])
    tok=rd(w/'input-tokens.json')
    refs=w/'out'/b['ar']
    stat=collections.Counter();res=[]
    for j in b['jobs'][:len(fs)]:
        u=j['key'];a=j['method'];fn=name(u,a);f=out/'requests'/fn
        x=rd(f);ref=x if ar else rd(refs/'requests'/name(u,'ar'))
        assert x['rid']==fn[:-5] and x['job_id']==j['job_id'] and x['assignment']==j
        assert x['phase']==stage and x['protocol_sha']==protocol and x['protocol']==plan and x['run_id']==root.name
        assert x['repeat']==0 and x['limit']==cap(stage) and x['method']==a and x['key']==u and x['group']==band(u)
        if j['turn']==2:
            z=rd(refs/'requests'/name(j['unit']+'-t1','ar'))
            v=rd(out/'bound'/(u+'.json'))
            assert v==rd(refs/'bound'/(u+'.json')) and v['history_sha256']==x['history_sha256']==z['output_sha256']==ih(z['ids'])
        else:
            v=tok[u];assert x['history_sha256']==''
        assert x['input_sha256']==ih(v['input_ids'])==v['input_sha256']==ref['input_sha256']
        assert x['input_tokens']==len(v['input_ids']) and x['output_sha256']==ih(x['ids'])==ref['output_sha256']
        assert x['ids']==ref['ids'] and x['finish']==ref['finish']
        n=x['output_tokens'];stop=x['finish']['type']
        assert n==len(x['ids']) and 1<=n<=x['limit'] and stop in ('stop','length')
        assert (stop!='length' or n==x['limit']) and (stop!='stop' or x['ids'][-1] in (248044,248046))
        assert not set(x['ids'][:-1])&{248044,248046}
        pts=x['packets']
        assert x['first_tokens']==1 and x['decode_tokens']==n-1 and pts[0]==[1,x['first_packet']] and pts[-1][0]==n
        assert all(r[0]>l[0] and r[1]>=l[1] for l,r in zip(pts,pts[1:]))
        assert x['end']>=pts[-1][1] and x['ttft']==x['first_packet']-x['start']>0
        assert x['decode_seconds']==x['end']-x['first_packet']>0 and x['seconds']==x['end']-x['start']
        if writer:
            for idx,(num,tm) in enumerate(pts):
                writer['packets'].writerow([j['job_id'],idx,num,tm-x['start']])
        seq=[]
        if ar:
            hist=x['graph_histogram'];assert hist.get('DECODE/1/1',0)>=n-1 and not hist.get('DECODE/1/0',0)
        else:
            rf=out/'rounds'/fn
            assert sha(rf)==x['rounds_sha256']
            seq=rd(rf)
            assert len(seq)==x['rounds']==x['verify_count']-x['non_emitting_rounds'] and x['non_emitting_rounds']>=0
            assert sum(r['k'] for r in seq)==x['proposed'] and sum(r['accepted'] for r in seq)==x['accepted']
            assert x['proposed']-len(seq)==x['graph_steps']==x['draft_steps']
            assert sum(len(r['decisions']) for r in seq)==x['decisions']
            cur=1;ring=[0,0,0];q=.75;last=None
            for idx,r in enumerate(seq):
                k=r['k'];l=r['accepted'];inc=r['after']-cur
                assert r['method']==a and r['group']==band(u) and r['before']==cur and r['graph']
                assert r['verify_width']==k+1 and 0<=l<=k<=15 and k>=1 and 0<inc<=l+1 and (inc==l+1 or r['after']==n)
                assert sum(r['bursts'])==r['draft_graph_steps']==k-1 and r['wall_ns']>0 and r['sync_ns']>=0
                ms,act=r['decisions'],r['actions']
                if a in DEPTHS:assert k==int(a[5:]) and not ms and not act and r['bursts']==[k-1]
                elif a=='hibana':
                    c=freeze[m]['c']
                    assert ms==[0] and act==[k] and r['ht']==idx and r['hlast']==last and r['hc']==c and abs(r['hq']-q)<1e-10
                    assert k==arg(q,c) and r['bursts']==[k-1]
                    last=[k,l,l+int(l<k)];q=.8*q+.2*l/last[-1]
                else:
                    assert a in (TAU,'svip-tuned') and ms and ms==list(range(1,ms[-1]+1))
                    assert act==[-1]*(len(ms)-1)+[k]
                    if a==TAU:
                        assert k==ms[-1]+1 and type(r['p12_extend'])==bool
                        if qual:assert [v['action'] for v in r['switch_checks']]==act
                    else:assert k==ms[-1] or (k==15 and ms[-1]==14)
                before=None
                if backend=='R':
                    before,ring=replay_step(*ring,k,l)
                    if qual or diag:
                        assert before==r['ring_before'] and ring==r['ring_after']
                        stat['flush']+=before[-1]
                if qual or diag:
                    z=x['input_tokens']+cur-1
                    assert r['verify_positions']==list(range(z,z+k+1)) and r['candidates'][0]==x['ids'][cur-1]
                    assert len(r['candidates'])==k+1
                if qual:
                    pre=next((t for t,(i1,i2) in enumerate(zip(r['candidates'][1:],r['argmax'])) if i1!=i2),k)
                    assert pre==l and r['raw_emitted']==r['argmax'][:l+1] and r['raw_emitted'][:inc]==x['ids'][cur:r['after']]
                stat[a]+=1;stat['full' if k==l else 'partial' if l else 'first']+=1
                extra=[]
                if diag:
                    dt={v['stage']:v['end_ms']-v['start_ms'] for v in r['timeline']}
                    extra=[r['gdn_ms'],r['attn_ms'],dt['target_verify'],dt['draft_graph'],dt['draft_extend']]
                    assert min(extra)>=0 and r['gdn_ms']>0 and r['attn_ms']>0
                if writer:
                    writer['rounds'].writerow([j['job_id'],idx,cur,r['after'],k,l,k+1,' '.join(map(str,ms)),' '.join(map(str,act)),r['wall_ns'],r['sync_ns'],r['switch_ns'],int(r.get('p12_extend',False)),r.get('feedback_read',0),r.get('hq',''),r.get('hc',''),r.get('pick_ns',''),before[2] if before else '',ih(r['candidates']) if diag else '',*(extra or ['']*5)])
                cur=r['after']
            assert cur==n
        res.append(dict(**j,stop=stop,raw_sha=sha(f),ids_equal=1,
            **{k:x[k] for k in ('input_tokens','input_sha256','history_sha256','output_tokens','output_sha256','decode_tokens','ttft','seconds','decode_seconds')},
            rounds=len(seq),proposed=x.get('proposed',0),accepted=x.get('accepted',0),extra_rounds=x.get('non_emitting_rounds',0)))
    if qual and not ar and not partial:
        assert all(stat[t]>0 for t in ('first','partial','full',TAU)) and (backend=='S' or stat['flush'])
        if stage=='qual':assert all(stat[t] for t in DEPTHS)
        if stage=='hqual':assert stat['hibana']
    return res,proof

def check_diagnostic_pairs(root,batches):
    pairs={};done=0;rounds=0
    for b in batches:
        if b['backend']=='A':continue
        out=root/'deploy'/b['model']/'out'/b['tag']/'rounds'
        for j in b['jobs']:
            k=(j['model'],j['gpu'],j['key'],j['method'])
            r=rd(out/name(j['key'],j['method']))
            sample=[(y['before'],y['after'],y['accepted'],y['verify_positions'],y['candidates']) for y in r]
            if k not in pairs:pairs[k]=(b['backend'],sample)
            else:
                other,previous=pairs.pop(k)
                assert other!=b['backend'] and sample==previous,('unmatched prefix or candidates',k)
                done+=1;rounds+=len(sample)
    assert not pairs and done==120 and rounds>=done
    save(root/'checks/diagnostics.json',dict(pairs=done,rounds=rounds))
