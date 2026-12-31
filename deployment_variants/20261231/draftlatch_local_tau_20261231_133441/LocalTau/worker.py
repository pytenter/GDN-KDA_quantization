#!/usr/bin/env python3
"""One process per physical GPU. All receipts are independently verified."""
import sys,os,subprocess,itertools,time,json,hashlib,math,socket,signal
from pathlib import Path
from staging import band,key,ih,rd,env
import controller104 as C, nativeaudit as NA
from suite import load,need,write,sha,tab,HERE
from grid import BLOCKS
def qual(g):
    out=[]
    for m in ['9B','4B']:
        for b in ['AR',*BLOCKS]:
            for u in ['probe-short','probe-stop','probe-speed8-long','probe-speed32-long']:
                names=[('ar','')] if b=='AR' else [('single104',t) for t in BLOCKS[b]]
                prefix='Q-'+g+'-'+m+'-'+u+'-'
                for a,t in names:
                    out.append(dict(job_id=prefix+b+'-'+a+t,phase='00_qual',gpu=g,model=m,unit=u,source='probe',turn='1',dataset=band(u),cap='128',
                                    actual_arm=a,arm=a,tau=t,rep='0',ref_ar=prefix+'AR-ar',mt_history='',block=b))
    return out
def method(j):
    a=j['actual_arm']
    if a=='single104':return 'dl'+j['tau'][-2:]
    return a
def signature(j):
    return (j['model'],j['source'],j['cap'],j['block'])
def label(j,ref=False):
    ph=j['phase']
    if ref and ph=='09_retest':ph='07_tau'
    return '-'.join([ph,j['source'],'g'+j['gpu'],'AR' if ref or j['actual_arm']=='ar' else 'SD'+j['block']])
def plans(rows,warm):
    for (m,src,limit,block),group in itertools.groupby(rows,signature):
        ar=block=='AR'
        part=list(group);first=part[0];tag=label(first);ref=label(first,True);g=first['gpu']
        meta={};route={};jobs=[]
        for j in part:
            a=method(j); k=key(j);rep=int(j['rep']); sig=k+':'+a+':'+str(rep)
            need(':' not in k and '/' not in k and sig not in meta and tag==label(j),'key collision')
            if j['actual_arm'] in C.SPECIAL:
                entry=[j['actual_arm'],j['tau'] or '0.40']
                need(route.setdefault(a,entry)==entry,'conflicting captures')
            else:need(a in ('ar','dv','specpp','svip-tuned','owo','ucbspec') or a in ['fixed'+str(k) for k in range(1,16)],'unresolved arm')
            meta[sig]=j;jobs.append([k,a,rep])
        t=dict(device=int(g),band='speed8',mode='test',rep=0,keys=list(dict.fromkeys(x[0] for x in jobs)),methods=list(dict.fromkeys(x[1] for x in jobs)),jobs=jobs,meta=meta,warm=warm[m],route=route,fold=m+'_'+g)
        mode='ar' if ar else ('p1check' if first['phase']=='00_qual' else 'm1formal')
        yield m,tag,ref,mode,limit,t,part
def filename(j,a=None):
    k=key(j);return f"early:{band(k)}:{k}:{a or method(j)}:{j['rep'] if not a else '0'}.json"
def proof(path,site,tag,mode,limit,t,m,p):
    ar=mode=='ar';a=rd(path/'manifest.json');i=t['device'];sm=site['models'][m]
    w=path.parent.parent
    assert a['gpu_uuid']==site['devices'][i] and a['gpu'].strip()=='NVIDIA GeForce RTX 4090'
    assert a['sglang']=='0.5.19' and a['model']==sm['model'] and a['ring']==32 and a['natural_stop'] and a['seed']==1 and a['kmax']==15
    assert rd(path/'controller.json')==rd(w/'frozen.json') and a['controller']==sha(path/'controller.json')
    assert a['p0']==dict(fix='aligned2',stage=mode,device=i)
    assert a['protocol']==sha(p) and a['code_sha256']==sha(w/'src/online3.py') and a['schedule']==tag
    assert a['cap']==int(limit) and a['executions']==t['jobs'] and a['methods']==t['methods']
    assert rd(path/'complete.json')==dict(passed=True,suite='ar' if ar else 'online',requests=len(t['jobs']))
    v=rd(path/'physical.json');args=a['argv']
    assert v['buffers']['temporal']['dtype']=='torch.float32' and v['ring_length']==32 and v['state_kv_dtype']=='torch.bfloat16'
    assert '--disable-cuda-graph' not in args and '--disable-radix-cache' in args
    assert str(args[args.index('--linear-replayssm-cache-len')+1])=='32'
    if tag.startswith('08_'):assert int(args[args.index('--context-length')+1])==8192
    if ar:
        assert '--speculative-algorithm' not in args
        return
    for flag,val in [('algorithm','NEXTN'),('num-steps','15'),('num-draft-tokens','16'),('eagle-topk','1')]:
        assert str(args[args.index('--speculative-'+flag)+1])==val
    assert rd(path/'mtp_check.json')==sm['mtp'][i]
    c=rd(path/'captures.json');x=rd(path/'graphs.json');b=rd(path/'target-path.json')
    assert c['target']==x['target_split_count']==x['draft_extend_split_count']==b['split_count']==32
    assert x['ring']==32 and x['real_and_graph_batch']==1 and not x['adaptive_controller']
    assert x['target_widths']==x['draft_extend_widths']==c['widths']==c['extend']==list(range(2,17))
    assert b['route']=='grouped' and b['partial_dtype']=='torch.float32'
    assert rd(path/'draft_kv.json')['dtype']=='torch.bfloat16' and rd(path/'action-parity.json')['passed']
    assert rd(path/'classifier.json')==dict(**sm['spec'],carry_dim=4096 if m=='9B' else 2560,start=2,graph=True)
    graphs=sum(14 if a=='stepwise' else 13 for a,tau in {C.runtime_key(*r) for r in t['route'].values()})
    assert rd(path/'dl-dispatch.json')==dict(route=t['route'],fold=t['fold'],graphs=graphs)
    if tag.startswith('09_retest-'):
        chosen=rd(w.parents[1]/'shortlist.json')['candidates']
        assert t['route']=={'dl'+u[-2:]:['single104',u] for u in ['0.40',*chosen]} and graphs==52
    else:
        assert t['route']=={'dl'+u[-2:]:['single104',u]for u in BLOCKS[tag[-1]]} and graphs==117
    if mode=='p1check':
        assert rd(path/'eager-graph.json')['pass_all'] and rd(path/'numeric.json')['tie']==[0,1,0]
        assert rd(path/'switches.json')['exhaustive']==480 and rd(path/'p12_checks.json')['comparisons']==2*15*69
def trajectories(j,x,rs,qual):
    arm=j['actual_arm'];pos=1;state={};trace=[];hist=[0]*15
    assert x['rounds']==len(rs)==x['verify_count']-x['non_emitting_rounds'] and x['non_emitting_rounds']>=0
    assert x['accepted']==sum(t['accepted'] for t in rs) and x['proposed']==sum(t['k'] for t in rs)
    assert x['decisions']==sum(len(t['decisions']) for t in rs) and x['proposed']-len(rs)==x['draft_steps']==x['graph_steps']
    for z in rs:
        k=z['k'];l=z['accepted'];inc=z['after']-pos;ms=z['decisions'];act=z['actions'];hist[k-1]+=1
        assert z['method']==method(j) and z['group']==x['group'] and z['before']==pos and z['graph']
        assert z['verify_width']==k+1 and 0<=l<=k<=15 and k>=1 and 0<inc<=l+1 and (inc==l+1 or z['after']==len(x['ids']))
        assert sum(z['bursts'])==z['draft_graph_steps']==k-1 and z['wall_ns']>0 and z['sync_ns']>=0
        if arm not in C.SPECIAL:
            NA.validate(z,key(j),arm,j['model'],x,pos,qual,state)
        else:
            assert act==[-1]*(len(act)-1)+[k]
            if arm=='stepwise':
                n=min(k,14);assert len(act)==n
            else:
                assert len(act)==k-1;n=min(k-1,13)
            if arm=='static5':assert k==5
            if arm in C.COST:
                op,d=C.COST[arm];assert d==k
                n=k if op=='read' else k-1
                if not qual:
                    cand=z['dl_chain'];assert len(cand)==k+1 and cand[0]==x['ids'][pos-1]
                    assert cand[1:1+min(l,inc)]==x['ids'][pos:pos+min(l,inc)]
                    trace.append([pos,z['after'],k,cand,l,act,ms[:k-1],z['verify_width']])
            assert ms==list(range(1,n+1))
        if qual:
            assert z['verify_positions']==list(range(x['input_tokens']+pos-1,x['input_tokens']+pos+k))
            assert z['candidates'][0]==x['ids'][pos-1] and z['raw_emitted'][:inc]==x['ids'][pos:pos+inc]
            assert z['raw_emitted']==z['argmax'][:l+1]
        pos=z['after']
    assert pos==len(x['ids'])
    return ' '.join(map(str,hist)),hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest() if trace else ''
def collect(w,j,tokens,plan_sha,site,run):
    k=key(j);a=method(j);ar=a=='ar';out=w/'out'/label(j);ref=w/'out'/label(j,True)
    f=out/'requests'/filename(j);x=rd(f);rec=x if ar else rd(ref/'requests'/filename(j,'ar'))
    assert x['assignment']==j and x['job_id']==j['job_id'] and x['rid']==f.stem and x['key']==k and x['method']==a and x['repeat']==int(j['rep']) and x['group']==band(k)
    assert x['protocol']==plan_sha and x['run_id']==x['protocol_sha']==rec['protocol_sha']==run
    assert rec['job_id']==j['ref_ar'] and rec['method']=='ar' and x['phase']==j['phase'] and x['limit']==int(j['cap'])
    if j['turn']=='2':
        b=rd(out/'bound'/(k+'.json'));u=j['unit']+'-t1';z=rd(ref/'requests'/('early:speed8:'+u+':ar:0.json'))
        assert z['job_id']==j['mt_history'] and b['history_sha256']==x['history_sha256']==ih(z['ids'])==z['output_sha256']
    else:b=tokens[k];assert x['history_sha256']==''
    assert x['input_tokens']==len(b['input_ids']) and x['input_sha256']==ih(b['input_ids'])==b['input_sha256']==rec['input_sha256']
    assert x['output_tokens']==len(x['ids']) and x['ids']==rec['ids'] and x['output_sha256']==ih(x['ids'])==rec['output_sha256'] and x['finish']==rec['finish']
    n=len(x['ids']);stop=x['finish']['type']
    assert stop in ('stop','length') and 1<=n<=x['limit'] and (stop!='length' or n==x['limit'])
    assert not set(x['ids'][:-1])&{248044,248046}
    if stop=='stop':assert x['ids'][-1] in (248044,248046)
    assert x['first_tokens']==1 and x['decode_tokens']==n-1
    pts=x['packets'];assert pts[0]==[1,x['first_packet']] and pts[-1][0]==n
    assert all(v[0]>u[0] and v[1]>=u[1] for u,v in zip(pts,pts[1:]))
    assert x['end']>=pts[-1][1] and x['first_packet']>x['start'] and x['seconds']==x['end']-x['start'] and x['decode_seconds']==x['end']-pts[0][1] and x['ttft']==pts[0][1]-x['start']
    if ar:
        gh=x['graph_histogram']
        assert gh.get('DECODE/1/1',0)>=n-1 and not gh.get('DECODE/1/0',0)
    hist=trace='' 
    if not ar:
        rf=out/'rounds'/f.name;assert sha(rf)==x['rounds_sha256']
        hist,trace=trajectories(j,x,rd(rf),j['phase']=='00_qual')
    return dict(**j,uuid=site['devices'][int(j['gpu'])],run_tag=run,audit_ok=1,ids_equal=1,receipt_sha256=sha(f),stop=stop,
                **{k:x[k] for k in ['input_tokens','input_sha256','history_sha256','output_sha256','output_tokens','ttft','decode_tokens','decode_seconds','seconds']},
                rounds=x.get('rounds',''),verifies=x.get('verify_count') or 0,calls=x.get('decisions',''),trace_sha256=trace,
                depth_hist=hist,proposed=x.get('proposed',''),accepted=x.get('accepted',''),raw=str(f.relative_to(w.parents[1])))
def ready(i):
    start=time.monotonic()
    while True:
        def query(q):
            return subprocess.check_output(['nvidia-smi','-i',str(i),'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
        need(query('gpu=uuid')==os.environ['DL_UUID'],'card reassigned')
        free=not query('compute-apps=pid') and int(query('gpu=memory.used'))<512
        for offset in (0,10):
            with socket.socket() as sock:
                try:sock.bind(('127.0.0.1',int(os.environ['DL_PORT'])+int(i)+offset))
                except OSError:free=False
        if free:return
        need(time.monotonic()-start<1800,'busy for 30 minutes. Resume when idle')
        print('Waiting for exclusive GPU and ports',i,flush=True);time.sleep(20)
def execute(cmd,ctx,log,i,out):
    for attempt in range(2):
        ready(i)
        with log.open('a') as h:
            print(time.strftime('%F %T'),cmd[3],attempt,file=h,flush=True)
            result=subprocess.run(cmd,env=ctx,stdout=h,stderr=subprocess.STDOUT)
            print(time.strftime('%F %T'),'exit',result.returncode,file=h,flush=True)
        if result.returncode==0:return
        if list(out.glob('*.divergence.json')) or attempt or not any(word in log.read_bytes()[-8192:] for word in (b'Address already in use',b'Connection reset by peer',b'Temporary failure',b'Broken pipe')):
            raise RuntimeError('engine failed; inspect '+str(log))
        time.sleep(20)
def work(root,rows,site,run,allow=True):
    warm={m:rd(root/'deploy'/m/'warm.json') for m in ['9B','4B']}
    res=[];last=None
    for m,tag,ref,mode,cap,t,part in plans(rows,warm):
        g=part[0]['gpu'];ph=part[0]['phase'];w=root/'deploy'/m;out=w/'out'/tag
        need(sha(w/'engine.sha256')==site['models'][m]['engine'] and sha(root/'private/messages.jsonl')==site['messages'],'deployment drift')
        if last!=m:
            tokens=rd(w/'input-tokens.json');last=m
        p=w/'plans'/(tag+'.json')
        if not allow:need(p.is_file(),'missing plan')
        write(p,{tag:t});digest=sha(p)
        need(not list(out.glob('*.divergence.json')),'retained token divergence '+tag)
        print(g,m,tag,len(part),'check' if (out/'complete.json').exists() else 'run',flush=True)
        if not (out/'complete.json').exists():
            need(allow,'incomplete '+tag)
            ctx=dict(os.environ,DL_MODEL_PATH=site['models'][m]['path'],DL_PLAN_SHA=digest,DL_PY=sys.executable)
            execute(['bash',str(HERE/'engine.sh'),m,tag,ref,ph,mode,cap],ctx,root/'logs'/(m+'-'+tag+'.log'),g,out)
        proof(out,site,tag,mode,cap,t,m,p)
        for j in part:
            try:res.append(collect(w,j,tokens,digest,site,run))
            except Exception:
                print('Bad receipt',j['job_id'],m,out,filename(j),flush=True);raise
    return res
def main():
    need(__debug__,'do not disable assertions')
    root=env('DL_ROOT');site=rd(env('DL_SITE'));run=os.environ['DL_RUN_TAG'];g=os.environ['DL_GPU']
    need(sha(root/'identity.json')==run and rd(root/'identity.json')['site']==sha(env('DL_SITE')),'seal')
    need(os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DL_UUID']==site['devices'][int(g)],'worker affinity')
    rows=load(env('DL_JOBS'));ph=os.environ['DL_PHASE']
    need(all(r['phase']==ph and r['gpu']==g for r in rows),'wrong part')
    output=Path(os.environ['DL_RESULTS']);data=work(root,rows,site,run,not output.exists())
    if ph=='00_qual':
        need(len(data)==len(qual(g)) and all({x['stop'] for x in data if x['model']==m}=={'stop','length'} for m in ['9B','4B']),'qualification coverage')
    write(output,tab(data))
if __name__=='__main__':main()
