"""CPU-only replay of all released rows and paired statistics, Python >=3.10 + numpy."""
from design import *
import sys,gzip, subprocess, numpy as np

def verify_trace(data,site,freeze):
    records={r['job_id']:r for r in data}
    assert len(records)==len(data)==len(set(x['raw_sha'] for x in data))
    expected=[j for s in scope(site) for b in grid(site,s,freeze) for j in b['jobs']]
    assert len(expected)==len(data)
    paired={}
    for x,z in zip(data,expected,strict=True):
        assert all(x[k]==str(v) for k,v in z.items()),x['job_id']
        k=(x['stage'],x['model'],x['gpu'],x['key'])
        if x['backend']=='A':assert k not in paired;paired[k]=x
        y=paired[k]
        assert all(x[f]==y[f] for f in ['input_sha256','output_sha256','history_sha256','output_tokens','input_tokens','stop'])
        assert x['history_sha256']==(paired[k[:-1]+(x['unit']+'-t1',)]['output_sha256'] if x['turn']=='2' else '')
        assert int(x['decode_tokens'])==int(x['output_tokens'])-1 and int(x['ids_equal'])==1
        assert 0<float(x['decode_seconds']) and abs(float(x['ttft'])+float(x['decode_seconds'])-float(x['seconds']))<1e-7
    seen=collections.defaultdict(lambda:[-1,0,0.])
    with gzip.open(HERE/'packets.csv.gz','rt') as f:
        for v in csv.DictReader(f):
            t=v['job_id'];x=records[t];n=int(v['tokens']);s=float(v['offset']);i=int(v['packet'])
            p=seen[t];assert i==p[0]+1 and n>p[1] and p[2]<=s<=float(x['seconds'])
            if i==0:assert n==1 and s==float(x['ttft'])
            seen[t]=[i,n,s]
    assert set(seen)==set(records) and all(seen[t][1]==int(records[t]['output_tokens']) for t in seen)
    state=collections.defaultdict(lambda:[0,1,0,0,.75,0,False])
    diags={};matched=collections.defaultdict(list)
    with gzip.open(HERE/'rounds.csv.gz','rt') as f:
        for v in csv.DictReader(f):
            t=v['job_id'];x=records[t]
            j,cur,prop,acc,q,wp,flush=state[t]
            k,l,n=map(int,(v['k'],v['accepted'],v['after']))
            assert int(v['idx'])==j and int(v['before'])==cur and 0<=l<=k<=15 and k>=1 and int(v['width'])==k+1
            assert 0<n-cur<=l+1 and (n-cur==l+1 or n==int(x['output_tokens']))
            assert int(v['wall_ns'])>0 and int(v['switch_ns'])>=0 and int(v['sync_ns'])>=0
            a=x['method'];dec=list(map(int,v['decisions'].split()));actions=list(map(int,v['actions'].split()))
            if a=='hibana':
                c=freeze[x['model']]['c']
                assert abs(float(v['q'])-q)<1e-10 and float(v['c'])==c and dec==[0] and actions==[k]
                scores=[sum(q**i for i in range(d+1))/(1+c*(d-1)) for d in range(1,16)]
                assert k==1+next(z for z,y in enumerate(scores) if y>=max(scores)-1e-12)
                q=0.8*q+0.2*l/(l+int(l<k))
            elif a in DEPTHS:assert a=='fixed'+str(k) and not dec and not actions
            else:
                assert a in ('svip-tuned',TAU) and dec==list(range(1,len(dec)+1)) and len(dec)>0 and actions==[-1]*(len(dec)-1)+[k]
                if a==TAU:assert k==len(dec)+1
                else:assert k==len(dec) or k==15 and len(dec)==14
            if x['backend']=='R':
                flush=flush or wp>16
                assert int(v['flush'])==int(flush)
                wp=(0 if flush else wp)+l+1; flush=wp+2*(k+1)>32
            else:assert v['flush']==''
            if x['stage']=='diag':
                key=(x['model'],x['dataset'],k,x['unit'],j)
                val=(cur,n,l,v['candidates_hash'])
                assert len(val[-1])==64
                if key in diags:
                    b,prev=diags.pop(key);assert b!=x['backend'] and prev==val,'unmatched diagnostic candidates or acceptance'
                else:diags[key]=(x['backend'],val)
                dt=[float(v[z+'_ms']) for z in ('gdn','attn','verify','draft','extend')]
                assert all(math.isfinite(z) and z>=0 for z in dt) and dt[0]>0
                matched[key[:3]+(x['backend'],)].append([*dt,int(v['flush'] or 0)])
            state[t]=[j+1,n,prop+k,acc+l,q,wp,flush]
    assert not diags
    for t,x in records.items():
        j,n,k,l=state[t][:4]
        assert int(x['rounds'])==j and int(x['proposed'])==k and int(x['accepted'])==l
        if x['backend']!='A':assert n==int(x['output_tokens'])
    if site=='sh':assert len(matched)==120
    return matched

def agg(v):
    def tot(k):return sum(float(x[k]) for x in v)
    r=tot('rounds')
    return dict(n=len(v),tok_s=tot('decode_tokens')/tot('decode_seconds'),e2e=tot('output_tokens')/tot('seconds'),
       rounds=int(r),kmean=tot('proposed')/r if r else 0,delivered=tot('decode_tokens')/r if r else 0,
       round_ms=1000*tot('decode_seconds')/r if r else 0,accepted=tot('accepted')/r if r else 0,
       ttft_ms=1000*tot('ttft')/len(v),extra_rounds=int(tot('extra_rounds')))
def curve(data,diag):
    groups=collections.defaultdict(list)
    for x in data:
        if x['stage']=='dev' and x['backend']!='A':groups[x['model'],x['dataset'],int(x['method'][5:]),x['backend']].append(x)
    out=[];events=[]
    for key,vs in sorted(groups.items()):
        m,d,k,b=key;r=dict(model=m,task=d,k=k,backend=b)
        out.append(dict(**r,**agg(vs)))
        if key in diag:
            a=np.array(diag[key])
            for typ,y in [('all',a)]+([('flush',a[a[:,-1]==1]),('no_flush',a[a[:,-1]==0])] if b=='R' else []):
                if not len(y):continue
                events.append(dict(**r,which=typ,N=len(y),flush_fraction=y[:,-1].mean() if b=='R' else '',
                   **{n:float(v) for n,v in zip(['gdn24_ms','attn8_ms','verify_ms','draft_ms','extend_ms'],y.mean(0)[:5])}))
    for v in out:
        z=next((x for x in out if x['model']==v['model'] and x['task']==v['task'] and x['backend']==v['backend'] and x['k']==v['k']-1),None)
        for k in ['round_ms','delivered','tok_s']:
            v['delta_'+k]=v[k]-z[k] if z else ''
    return out,events
def comparison(data,site,freeze,nboot=B):
    sh=site=='sh';ds=SPEED if sh else TASKS
    groups=collections.defaultdict(list)
    for x in data:
        if x['stage'] not in ('test','short','long'):continue
        m=x['model'];d=x['dataset'];b=x['backend'];a=x['method']
        if not sh:labels=[{'ar':'AR','hibana':'Hibana','svip-tuned':'SVIP',TAU:'TAU40'}.get(a,'Fixed')]
        elif b=='A':labels=['AR']
        elif a==TAU:labels=[b+'-TAU40']
        else:
            k=int(a[5:]);labels=[]
            if k==freeze[m][d][b]:labels.append(b+'-Fixed')
            if k==5:labels.append(b+'-k5')
        assert labels
        for lab in labels:groups[m,d,lab].append(x)
    names=['AR','S-Fixed','S-TAU40','R-Fixed','R-TAU40','S-k5','R-k5'] if sh else ['AR','Fixed','SVIP','Hibana','TAU40']
    contrasts=([('interaction',[4,1],[3,2]),('S gain',[2],[1]),('R gain',[4],[3]),
       ('R/S fixed',[3],[1]),('R/S TAU',[4],[2]),('R/S k5',[6],[5]),('S TAU/k5',[2],[5]),('R TAU/k5',[4],[6]),('interaction k5',[4,5],[6,2])] if sh else
       [('TAU/Hibana',[4],[3]),('TAU/Fixed',[4],[1]),('TAU/SVIP',[4],[2]),('TAU/AR',[4],[0]),('Hibana/Fixed',[3],[1]),('Hibana/AR',[3],[0])])
    results=[];rates=[];bycard=[];replica=[]
    for m in MODELS:
        overall=np.zeros((nboot+1,len(names),2))
        for d in list(ds)+['Macro']:
            if d=='Macro':score=overall
            else:
                score=np.zeros_like(overall)
                for a in names:
                    vs=groups[m,d,a]
                    rates.append(dict(model=m,task=d,method=a,**agg(vs)))
                    for i in gpus(site):
                        bycard.append(dict(model=m,task=d,gpu=i,method=a,**agg([v for v in vs if int(v['gpu'])==i])))
                    if sh and a!='AR':
                        for rep in '01':replica.append(dict(model=m,task=d,rep=rep,method=a,**agg([v for v in vs if v['repeat']==rep])))
                for i in gpus(site):
                    vs=[x for x in groups[m,d,'AR'] if int(x['gpu'])==i]
                    units=sorted({x['unit'] for x in vs});index={u:j for j,u in enumerate(units)}
                    z=np.zeros((len(units),len(names),4))
                    for a,lab in enumerate(names):
                        for x in groups[m,d,lab]:
                            if int(x['gpu'])!=i:continue
                            z[index[x['unit']],a]+=np.array([float(x[t]) for t in ('decode_tokens','decode_seconds','output_tokens','seconds')])
                    assert np.all(z[:,:,1]>0)
                    strata=collections.defaultdict(set)
                    for x in vs:strata[x['stratum']].add(index[x['unit']])
                    assert sum(map(len,strata.values()))==len(units)
                    rng=np.random.default_rng(int(rank(m+d+str(i))[:12],16))
                    for s in range(0,nboot+1,2000):
                        count=min(2000,nboot+1-s);draw=np.zeros((count,len(units)))
                        for ids in strata.values():
                            q=len(ids);draw[:,sorted(ids)]=rng.multinomial(q,np.ones(q)/q,size=count)
                        if s==0:draw[0]=1
                        y=(draw@z.reshape(len(units),-1)).reshape(count,len(names),4)
                        assert np.all(y[:,:,0]>0)
                        score[s:s+count]+=np.log(y[:,:,::2]/y[:,:,1::2])/len(gpus(site))
                overall+=score*(.5 if sh else (.125 if d in SPEED else .25))
            for label,num,den in contrasts:
                for j,metric in enumerate(('decode','e2e')):
                    ratios=np.exp(score[:,num,j].sum(1)-score[:,den,j].sum(1))
                    delta=100*(ratios-1)
                    lo,hi=np.quantile(delta[1:],[.025,.975])
                    main=j==0 and d!='Macro' and label==contrasts[0][0]
                    alpha=.025/(4 if sh else 10)
                    cl,ch=np.quantile(delta[1:],[alpha,1-alpha]) if main else ('','')
                    results.append(dict(model=m,task=d,contrast=label,metric=metric,ratio=ratios[0],pct=delta[0],low95=lo,high95=hi,
                        simultaneous_level=1-2*alpha if main else '',sim_low=cl,sim_high=ch))
    return rates,results,bycard,replica
def render(site,freeze,curves,events,rates,results):
    sh=site=='sh'
    names=['AR','S-Fixed','S-TAU40','R-Fixed','R-TAU40','S-k5','R-k5'] if sh else ['AR','Fixed','SVIP','Hibana','TAU40']
    ds=SPEED if sh else TASKS
    title='Snapshot and ReplaySSM' if sh else 'Hibana-style MTP on ReplaySSM'
    md=['# '+title,'','Qwen3.5-9B / 4B，RTX 4090，TP1，batch 1，FP32 GDN，BF16 KV，原生 NEXTN 单链，严格贪心。所有投机请求都已在服务器核对同卡 aligned2 AR、输入和停止原因。公开记录只支持摘要和统计复核。','']
    if sh:md+=['S 为逐位置完整 FP32 Snapshot，沿用原生快照池与提交，验证递推对齐 aligned2。R 为 32 槽 ReplaySSM。各自开发题选固定 k。共同 k=5 与最优 k 重合时共享同一批计时。每题投机两次，交换后端先后。','',
        '主比较为 (R-TAU40 / R-Fixed) / (S-TAU40 / S-Fixed) − 1。正值只表示本次 R 的相对收益更大。四格同时区间为 98.75%。固定 k 扫描和 GPU 事件诊断分开报告。事件计时带插桩，验证区间包含递推和注意力，不应相加。','']
    else:md+=['Hibana-style 按 arXiv:2611.10469 §3.3.1 式 (2) 适配，q0=0.75，按轮 EMA 新样本权重 0.2，k=1..15。开发题按模型拟合 c。此处比较控制规则，未复现完整 Hibana 系统。主比较 TAU40 / Hibana，十格同时区间为 99.5%。每个请求计时一次。','']
    md+=['复用既有冻结题单。绝对速度为总 token / 总秒，decode 扣首包。倍率在卡内按总量计算后跨卡等权几何平均。按题配对分层重采样 50,000 次，绑定同题重复与 MT 两轮。区间仅反映题间不确定性。综合倍率按基准等权几何平均，SPEED 两档平分权重。','',
        '冻结参数','', '```json',json.dumps(freeze,indent=2),'```','']
    tex=[r'\documentclass[10pt]{article}',r'\usepackage[margin=16mm]{geometry}',r'\usepackage{booktabs,graphicx}',r'\begin{document}',r'\section*{'+title+'}']
    def table(label,headers,body):
        md.extend(['## '+label,'','| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(line)+' |' for line in body]+[''])
        tex.extend([r'\subsection*{'+label.replace('%',r'\%')+'}',r'\begin{center}\small',r'\resizebox{0.90\linewidth}{!}{\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',' & '.join(headers).replace('%',r'\%')+r' \\',r'\midrule'])
        tex.extend(' & '.join(line)+r' \\' for line in body)
        tex.extend([r'\bottomrule',r'\end{tabular}}\end{center}'])
    for metric in ('decode','e2e'):
        if metric=='e2e':tex.append(r'\newpage')
        rkey='tok_s' if metric=='decode' else 'e2e'
        lookup={(x['model'],x['task'],x['method']):x[rkey] for x in rates}
        tab=[]
        for m in MODELS:
            for d in ds:tab.append([m,d]+[f'{lookup[m,d,a]:.3f}' for a in names])
        table(metric+' throughput (tok/s)',['Model','Task']+names,tab)
        main='interaction' if sh else 'TAU/Hibana'
        tab=[]
        for x in results:
            if x['metric']!=metric or x['contrast']!=main:continue
            tab.append([x['model'],x['task']]+[f'{x[k]:+.3f}' if x[k]!='' else '--' for k in ('pct','low95','high95','sim_low','sim_high')])
        table(main+' '+metric+' gain (%)',['Model','Task','Gain','Low 95','High 95','Low adj.','High adj.'],tab)
    if sh:
        ev={(x['model'],x['task'],x['k'],x['backend']):x for x in events if x['which']=='all'}
        for m in MODELS:
            tex.append(r'\newpage')
            for d in ds:
                tab=[]
                for k in range(1,16):
                    line=[str(k)]
                    for b in 'SR':
                        v=next(x for x in curves if (x['model'],x['task'],x['k'],x['backend'])==(m,d,k,b))
                        line.extend([f'{v[z]:.3f}' for z in ('tok_s','delivered','round_ms')]+[f"{ev[m,d,k,b]['gdn24_ms']:.3f}"])
                    tab.append(line)
                table('Dev '+m+' '+d,['k']+[b+' '+z for b in 'SR' for z in ['tok/s','del./r','ms/r','GDN ms*']],tab)
        md+=['* GDN ms 为独立诊断的 24 层递推区间总和，未包含图外状态提交。详见 stages.csv。']
        tex.append(r'* GDN ms sums the 24 recurrent intervals in a separate diagnostic pass. Commit outside these intervals is excluded.')
    tex.append(r'\end{document}')
    return {'REPORT.md':'\n'.join(md).encode(),'paper.tex':'\n'.join(tex).encode()}
def compute():
    info=rd(HERE/'run.json');site=info['site'];data=rows(HERE/'requests.csv')
    assert len(data)==info['timings'] and info['bootstrap']==B
    freeze=calibrate(site,data)
    assert freeze==info['selection']
    evidence=rd(HERE/'evidence.json')
    assert [e['tag'] for e in evidence]==[b['tag'] for stage in scope(site) for b in grid(site,stage,freeze)]
    for e in evidence:
        if e['backend']=='A':continue
        assert e['dispatch']['backend']==e['backend'] and e['buffers']['temporal']['dtype']=='torch.float32'
        assert ('intermediate_ssm' in e['buffers'])==(e['backend']=='S')
    diag=verify_trace(data,site,freeze)
    curves,ev=curve(data,diag)
    rates,results,cards,reps=comparison(data,site,freeze)
    files=render(site,freeze,curves,ev,rates,results)
    for k,xs in [('scan' if site=='sh' else 'calibration',curves),('stages',ev),('rates',rates),('comparisons',results),('per_card',cards),('by_repeat',reps)]:
        if xs:files[k+'.csv']=csvb(xs)
    return files
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--make'])
    if not sys.argv[1:]:
        for line in (HERE/'CHECKSUMS.sha256').read_text().splitlines():
            digest,rel=line.split('  ',1)
            assert not Path(rel).is_absolute() and '..' not in Path(rel).parts and sha(HERE/rel)==digest,rel
    for k,v in compute().items():
        if sys.argv[1:]:save(HERE/k,v)
        elif k.endswith('.csv'):
            old=rows(HERE/k);new=list(csv.DictReader(io.StringIO(v.decode())))
            for a,b in zip(old,new,strict=True):
                assert a.keys()==b.keys()
                for col,y in a.items():
                    if y!=b[col]:assert math.isclose(float(y),float(b[col]),rel_tol=1e-9,abs_tol=1e-9),(k,col)
        else:assert v==(HERE/k).read_bytes(),k
    print('PASS: job coverage, paired receipts, actions, clocks, selection, intervals and tables')
