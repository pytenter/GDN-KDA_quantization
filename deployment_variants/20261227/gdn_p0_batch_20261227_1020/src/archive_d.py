"""Re-read sealed private batches. Only timing, hashes and request counts leave the measurement zone."""
import os,tempfile,subprocess,json,zipfile,shutil,sys,csv,io
from logic_d import *
def csvb(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:canonical(v).decode() if type(v) in (dict,list) else v for k,v in r.items()})
    return out.getvalue().encode()
def verify_group(d,f,profile,devices):
    r=read(f)
    s=r['split'];backend=r['backend'];k=r['k'];rep=r['rep'];m=r['model'];b=r['batch'];i=r['gpu']
    c=check_trace(r); assert canonical(c)==canonical(r['summary'])
    assert r['protocol']==profile and r['limit']==256
    if backend!='A':
        p=d/'raw'/key(m,b,i,s,'A',0,rep if s=='test' else 0)/f.name
        assert not compare(r,read(p))
    if s!='qual':assert not c['times']
    data=read(d/'data'/(m+'.panel.json'))['panel'][s]
    js=[x for x in jobs(s,b,i,rep) if x['group']==r['group']]
    assert len(js)==1 and len(js[0]['indices'])==len(r['requests'])
    meta=dict(model=m,B=b,gpu=i,stage=s,arm=arm(backend,k),rep=rep,group=r['group'])
    out=[]
    for idx,row in zip(js[0]['indices'],r['requests'],strict=True):
        assert data[idx]['input_sha256_uint32le']==row['input_sha'] and data[idx]['id']==row['id']
        out.append(dict(**meta,index=idx,source=row['id'],input_hash=row['input_sha'],n_input=row['n_input'],
                   output_hash=row['sha'],stop=row['stop'],output=len(row['tokens']),first=row['first'],ttft_ns=row['ttft_ns'],
                   rounds=row['round_count'],proposed=row['proposed'],accepted=row['accepted'],delivered=row['delivered']))
    return dict(**meta,**c,protocol_id=profile,peak_allocated=r['allocated'],peak_reserved=r['reserved'],batch_hash=sig(f.read_bytes())),out
def collect(model,which,profile):
    home=Path(__file__).resolve().parents[1]
    ops=home/'ops'
    out=home/'reports';out.mkdir(exist_ok=True)
    name=f'P0_D_{model}_{which}'
    if (out/(name+'.ok.json')).exists():
        assert sig((out/(name+'.zip')).read_bytes())==read(out/(name+'.ok.json'))['sha256']
        return
    d=Path(tempfile.mkdtemp(dir=out))/name;d.mkdir()
    rows=[];requests=[];matrix=[]
    plan=read(ops/'protocol.json')
    receipt(d/'protocol.json',plan)
    receipt(d/'lineage.json',dict(site=plan['site'],profile=profile,predecessor=PRIOR,fixed_and_ar_blocks=len(inherited()['blocks']),legacy_profile=PARENT_ID if plan['site']=='sh' else None,
      copied_blocks=len(legacy()['blocks']) if plan['site']=='sh' else 0,
      scope='Reused sealed non-adaptive blocks only, per-block protocol_id retained. Rebuilt adaptive draft attention metadata for each capture size. All TAU40 qualification and measurements use this revision.'))
    receipt(d/'panel.json',read(home/'data'/(model+'.panel.json')))
    if which=='final':receipt(d/'freeze.json',read(ops/model/'freeze.json'))
    for ok in sorted((home/'raw'/model).rglob('ok.json')):
        meta=read(ok)
        check_block(ok,meta['protocol'],profile)
        for fn,h in meta['batches']:
            f=ok.parent/fn
            assert sig(f.read_bytes())==h
            r,z=verify_group(home,f,meta['protocol'],None)
            if which=='D1' and (r['arm'] not in ('A0','S3','R3') or r['stage']=='dev'):continue
            rows.append(r);requests.extend(z)
    for p in sorted((home/'private').glob(model+'-*')):
        if not (p/'args.json').exists():continue
        y=read(p/'args.json');phase=read(p/'phase.json') if (p/'phase.json').exists() else {'step':'bootstrap'}
        f=ops/'unavailable'/f"{model}-{y['batch']}-{y['gpu']}-{arm(y['backend'],y['k'])}.json"
        failed=read(f) if f.exists() else {}
        state='pass' if (p/'done.json').exists() else failed.get('kind','interrupted') if failed.get('attempt')==p.name else 'interrupted'
        peak=read(p/'peak.json') if (p/'peak.json').exists() else {}
        physical=read(p/'physical.json') if (p/'physical.json').exists() else {}
        rt=physical.get('runtime',{})
        opts=read(p/'server.json') if (p/'server.json').exists() else {}
        r=dict(model=model,B=y['batch'],gpu=y['gpu'],arm=arm(y['backend'],y['k']),steps=y['stages'],state=state,
               last_phase=phase['step'],time_unix=phase.get('ts'),peak_mib=peak.get('peak_mib'),device_bytes=opts.get('memory'),
               delta_graph_bytes=rt.get('graph_free_delta'),kv_capacity=rt.get('token_capacity'),
               replay_length=physical.get('actual',{}).get('ring_length'),target_captures=rt.get('captures'),
               extend_captures=rt.get('draft_ext'),memory=physical.get('actual',{}).get('buffers'))
        if (p/'first_divergence.json').exists():
            err=read(p/'first_divergence.json');r.update(first_error=err['id'],position=err['first'],round=err['round'],slot=err['slot'])
        matrix.append(r)
    assert rows
    receipt(d/'batches.csv.gz',csvb(rows));receipt(d/'requests.csv.gz',csvb(requests));receipt(d/'capacity.csv',csvb(matrix))
    receipt(d/'slot_tests.json',[read(ops/f'slots_{i}.json') for i in range(2)])
    for f in ['recompute_d.py','render_d.py']:shutil.copyfile(home/'src'/f,d/f)
    subprocess.run([sys.executable,'-B','recompute_d.py','--write'],cwd=d,check=True)
    subprocess.run([sys.executable,'-B','recompute_d.py'],cwd=d,check=True)
    for arg in [['--write'],[]]:
        subprocess.run([sys.executable,'-B','render_d.py',*arg],cwd=d,check=True)
    files=sorted(d.iterdir())
    receipt(d/'SHA256SUMS',''.join(sig(p.read_bytes())+'  '+p.name+'\n' for p in files).encode())
    with zipfile.ZipFile(d.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.iterdir()):z.write(p,name+'/'+p.name)
    archive=out/(name+'.zip')
    assert not archive.exists() or sig(archive.read_bytes())==sig(d.with_suffix('.zip').read_bytes())
    if not archive.exists():d.with_suffix('.zip').rename(archive)
    receipt(out/(name+'.ok.json'),dict(sha256=sig(archive.read_bytes()),groups=len(rows),requests=len(requests),profile=profile))

