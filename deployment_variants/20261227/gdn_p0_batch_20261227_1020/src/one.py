"""One isolated SGLang engine per measured backend, depth & concurrent capacity."""
from logic_d import *
import shutil,sys
from argparse import ArgumentParser
from types import SimpleNamespace
from time import perf_counter_ns as ns
env=json.loads(os.environ['D_ARGS'])
root=Path(os.environ['D_HOME'])
out=Path(os.environ['EARLY_ONLINE_OUT'])
backend=env['backend'];m=env['model'];b=env['batch'];gpu=env['gpu'];k=env['k'];ar=backend=='A'
assert __debug__ and os.environ['D_GO']=='validated'
assert os.environ['MOTIVATION_GPU']==os.environ['CUDA_VISIBLE_DEVICES']==os.environ['EXT_GPU_UUID']
os.environ['MOTIVATION_CONFIG']={'A':'A','R':'B-Replay','S':'B-Snapshot'}[backend]
def note(step,**kw):
    receipt(out/'phase.json',dict(step=step,ts=time.time(),**kw),True)
    print('D_STATE',step,kw,flush=True)
def run_batch(e,rows,split,g,rep,limit):
    sampling=dict(temperature=0,top_k=1,top_p=1.,sampling_seed=1,max_new_tokens=limit,ignore_eos=True,no_stop_trim=True)
    last={};first={};pkts=[];cut=None;n=len(rows)
    start=ns()
    for item in e.generate(input_ids=[c['input_ids'] for c in rows],sampling_params=sampling,stream=True):
        t=ns()-start
        idx=item.get('index',0);meta=item['meta_info'];size=meta['completion_tokens']
        if size:
            first.setdefault(idx,(t,size))
            pkts.append((idx,size,t))
            if cut is None and len(first)==n:
                cut=t;early=sum(({j:count for j,count,tm in pkts}).values())
        last[idx]=item
    wall=ns()-start
    assert len(last)==len(first)==n and 0<cut<wall
    reqs=[];ids={}
    for j,c in enumerate(rows):
        packet=last[j];meta=packet['meta_info'];output=packet['output_ids']
        assert meta['prompt_tokens']==c['prompt_tokens'] and meta['completion_tokens']==len(output)
        assert not meta.get('num_retractions',0) and not meta.get('cached_tokens',0)
        ids[meta['id']]=j
        reqs.append(dict(id=c['id'],input_sha=c['input_sha256_uint32le'],n_input=c['prompt_tokens'],
            sha=digest(output),tokens=output,first=first[j][1],ttft_ns=first[j][0],verify=meta.get('spec_verify_ct') or 0,
            stop=meta['finish_reason']['type']))
    assert len(ids)==n
    runtime=e.get_server_info()['internal_states'][0]['d_runtime']
    rr=out/'last.private.json'
    rounds=read(rr)
    for r in rounds:r['indices']=[ids[v] for v in r.pop('rids')]
    record=dict(model=m,gpu=gpu,batch=b,backend=backend,k=k,protocol=env['protocol'],split=split,group=g,rep=rep,
       requests=reqs,limit=limit,rounds=rounds,packets=pkts,wall_ns=wall,cut_ns=cut,decode_ns=wall-cut,decode_n=limit*n-early,
       allocated=runtime['allocated'],reserved=runtime['reserved'])
    receipt(out/'inspect.json.gz',record,True)
    checks=check_trace(record)
    record.update(summary=checks)
    assert checks['full']>0,('no full live schedule',n,checks['alive'])
    if split=='qual':assert checks['full']>=min(8,(limit-1)//16)
    if split in ('test','dev'):assert not checks['times']
    if split=='qual' and not ar:assert checks['times'].get('verify_commit',0)>0
    return record
def physical(e):
    srv=e.get_server_info()['internal_states'][0]
    info=srv['motivation'];rt=srv['d_runtime']
    receipt(out/'physical.json',dict(runtime=rt,actual=info))
    assert info['state_kv_dtype']=='torch.bfloat16' and info['buffers']['temporal']['dtype']=='torch.float32'
    if backend=='S':
        assert info['snapshot'] and not info['periodic_replay'] and info['buffers']['intermediate_ssm']['dtype']=='torch.float32'
        assert info['buffers']['intermediate_ssm']['shape'][2]>=int(k+1 if k!='tau' else 16)
    else:
        assert info['ring_length']==32 and not info['snapshot']
        if not ar:assert info['periodic_replay']
    if not ar:
        assert len(read(out/'mtp_check.json'))==15 and rt['target_splits']==rt['extend_splits']==32
        assert read(out/'target-path.json')['split_count']==32
def main():
    note('imports')
    import torch,triton,sglang,runner,hooks
    from sglang.srt.server_args import ServerArgs
    assert sglang.__version__=='0.5.19' and torch.cuda.device_count()==1
    device=torch.cuda.get_device_properties(0)
    assert 'GPU-'+str(device.uuid).removeprefix('GPU-')==os.environ['MOTIVATION_GPU']
    assert device.name=='NVIDIA GeForce RTX 4090'
    inputs=read(root/'data'/f'{m}.private.json')
    for dataset in inputs.values():
        for x in dataset:assert digest(x['input_ids'])==x['input_sha256_uint32le']
    opt=SimpleNamespace(config=os.environ['MOTIVATION_CONFIG'],batch=b,eager=False,
        phase='gsm',mem_fraction=.94,port=50121+gpu)
    context=512
    prefill=2048
    argv=runner.flags(opt,Path(os.environ['M']),context,(context+32)*b,prefill)
    def setv(x,y):argv[argv.index('--'+x)+1]=str(y)
    shape=json.loads(argv[argv.index('--cuda-graph-config')+1]);shape['decode']['bs']=list(range(1,b+1))
    setv('cuda-graph-config',json.dumps(shape))
    if ar:argv+=['--enable-linear-replayssm','--linear-replayssm-cache-len','32']
    else:
        K=15 if k=='tau' else k
        setv('speculative-num-steps',K);setv('speculative-num-draft-tokens',K+1)
        if backend=='R':setv('linear-replayssm-cache-len',32)
    argv+=['--encoder-bootstrap-port',str(50131+gpu)]
    receipt(out/'server.json',dict(plan=env,argv=argv,torch=torch.__version__,triton=triton.__version__,
       sglang=sglang.__version__,memory=device.total_memory))
    parser=ArgumentParser();ServerArgs.add_cli_args(parser)
    parsed=ServerArgs.from_cli_args(parser.parse_args(argv))
    hooks.install()
    done,thread,samples=runner.peak_monitor()
    e=None;mark=out/'instrument'
    try:
        mark.touch()
        note('engine_load_pool_and_capture')
        e=sglang.Engine(server_args=parsed)
        physical(e)
        note('warmup')
        warm=run_batch(e,inputs['warm'][:b],'warm',0,0,32)
        receipt(out/'warm.private.json.gz',warm)
        times=[]
        for split,rep in env['stages']:
            note(split,rep=rep)
            if split in ('test','dev'):
                mark.unlink(missing_ok=True)
                e.get_server_info()
                # Probe-free timed mode is independently warmed after the diagnostic path.
                warm=run_batch(e,inputs['warm'][:b],'warm',0,0,32)
            dest=root/'raw'/key(m,b,gpu,split,backend,k,rep)
            refs=root/'raw'/key(m,b,gpu,split,'A',0,rep if split=='test' else 0)
            cases=inputs[split]
            js=jobs(split,b,gpu,rep)
            verified=[]
            for group in js:
                j=group['group'];f=f'batch{j:04d}.json.gz';p=dest/f
                if not p.exists():
                    fresh=run_batch(e,[cases[i] for i in group['indices']],split,j,rep,256)
                    receipt(p,fresh)
                r=read(p)
                assert r['protocol']==env['protocol'] and r['group']==j and r['rep']==rep
                assert [c['id'] for c in r['requests']]==[cases[i]['id'] for i in group['indices']]
                assert canonical(check_trace(r))==canonical(r['summary'])
                if not ar:
                    err=compare(r,read(refs/f))
                    if err:
                        receipt(out/'first_divergence.json',err)
                        raise RuntimeError('AR divergence')
                verified.append((f,sig(p.read_bytes())))
                times.append([r['decode_n'],r['decode_ns']])
                print('D_BATCH',split,rep,j,r['decode_n'],r['decode_ns'],flush=True)
            receipt(dest/'ok.json',dict(protocol=env['protocol'],batches=verified))
        note('shutdown')
    finally:
        try:
            if e is not None:e.shutdown()
        finally:
            done.set();thread.join()
            receipt(out/'peak.json',dict(peak_mib=max((s[1] for s in samples),default=None),n=len(samples)))
    receipt(out/'done.json',dict(protocol=env['protocol'],passed=True,groups=len(times)))
if __name__=='__main__':main()
elif __name__=='__mp_main__':
    import hooks
    hooks.install()

