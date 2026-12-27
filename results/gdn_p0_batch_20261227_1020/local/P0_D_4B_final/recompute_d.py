"""Standalone P0-D reproduction from anonymous paired batch receipts. Requires Python 3.10+ & NumPy."""
import sys,csv,io,collections,itertools,gzip,json,math
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
def read(f):
    p=here/f
    with (gzip.open(p,'rt') if f.endswith('.gz') else p.open()) as s:return list(csv.DictReader(s))
def rows(data):
    if not data:return b''
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    for t in data:w.writerow({k:f'{v:.3f}' if isinstance(v,(float,np.floating)) else v for k,v in t.items()})
    return buf.getvalue().encode()
def save(f,v):
    val=v.encode() if isinstance(v,str) else v
    if '--write' in sys.argv:(here/f).write_bytes(val)
    else:assert (here/f).read_bytes()==val,f
def n(r,k):return int(r[k])
def total(rs,k):return sum(n(r,k) for r in rs)
def key(r):return (r['stage'],n(r,'B'),n(r,'gpu'),r['arm'],n(r,'rep'),n(r,'group'))
def check(batch,records):
    idx={key(b):b for b in batch}
    assert len(idx)==len(batch)
    by=collections.defaultdict(list);ar={}
    for a in records:
        t,b,g,m,r,j=key(a)
        assert n(a,'output')==256 and n(a,'delivered')==255 and a['stop']=='length'
        assert n(a,'accepted')<=n(a,'proposed') and n(a,'rounds')>0
        if m=='A0':
            u=t,b,g,r,j,a['source']
            assert u not in ar
            ar[u]=(a['input_hash'],a['output_hash'])
        by[key(a)].append(a)
    assert set(idx)==set(by)
    for k,ls in by.items():
        t,b,g,m,r,j=k; z=idx[k]
        assert len(ls)==n(z,'initial')<=b and len({x['source'] for x in ls})==len(ls)
        assert n(z,'emissions')==total(ls,'delivered') and n(z,'accepted')==total(ls,'accepted')
        assert n(z,'active_rounds')==total(ls,'rounds') and n(z,'proposed')==total(ls,'proposed')
        assert n(z,'graph_rows')==n(z,'valid_rows')+n(z,'padding')
        assert total(ls,'output')==n(z,'total_n') and 0<n(z,'decode_n')<=total(ls,'delivered')
        assert 0<n(z,'decode_ns')<n(z,'wall_ns') and n(z,'full')>0
        assert sum(json.loads(z['schedule']).values())==n(z,'hardware_rounds')
        assert sum(json.loads(z['alive']).values())==n(z,'hardware_rounds')
        if t in ['test','dev']:
            assert j%2==g and [n(a,'index') for a in ls]==list(range(j*b,min((j+1)*b,256 if t=='test' else 104)))
        for a in ls:assert ar[t,b,g,r,j,a['source']]==(a['input_hash'],a['output_hash'])
def complete(z,t,b):
    reps=3 if t=='test' else 1
    count=256 if t=='test' else 104
    return len(z)==reps*math.ceil(count/b) and all(sum(n(x,'initial') for x in z if n(x,'rep')==r)==count for r in range(reps))
def summary(z):
    q=lambda k:total(z,k)
    return dict(decode=1e9*q('decode_n')/q('decode_ns'),e2e=1e9*q('total_n')/q('wall_ns'),
        batches=len(z),requests=q('total_n')//256,tokens=q('decode_n'),seconds=q('decode_ns')/1e9,
        active=q('active_rounds')/q('hardware_rounds'),full_pct=100*q('full')/q('hardware_rounds'),
        k=q('proposed')/q('active_rounds'),L=q('accepted')/q('active_rounds'),
        N=q('emissions')/q('active_rounds'),ms=q('decode_ns')/1e6/q('hardware_rounds'),
        rounds=q('hardware_rounds'),mixed=q('mixed_k'),valid_positions=q('valid_rows'),padding=q('padding'),
        pad_pct=100*q('padding')/q('graph_rows'),extra_draft=q('proposal_padding'),
        read_us=q('sync_ns')/1e3/q('hardware_rounds'),switch_us=q('switch_ns')/1e3/q('hardware_rounds'),
        peak_alloc_mib=max(n(x,'peak_allocated') for x in z)/2**20)
def array(v,metric,card,rep=None):
    d=collections.defaultdict(lambda:np.zeros(2))
    for x in v:
        if n(x,'gpu')!=card or rep is not None and n(x,'rep')!=rep:continue
        d[n(x,'group')]+=([n(x,'decode_n'),n(x,'decode_ns')] if metric=='decode' else [n(x,'total_n'),n(x,'wall_ns')])
    return np.stack([d[j] for j in sorted(d)])
def paired(v,metric,rng,rep=None):
    out=[];dist=[];count=0
    for gpu in [0,1]:
        x=np.stack([array(g,metric,gpu,rep) for g in v])
        nb=x.shape[1];count+=nb
        def ratio(y):
            p=y[...,0]/y[...,1];res=p[0]/p[1]
            if len(v)==4:res/=p[2]/p[3]
            return res
        out.append(float(ratio(x.sum(1))))
        if rep is None:
            w=rng.multinomial(nb,np.full(nb,1/nb),size=10000)
            dist.append(ratio(w@x))
    point=100*(math.sqrt(out[0]*out[1])-1)
    if rep is not None:return point
    lo,hi=np.percentile((np.sqrt(dist[0]*dist[1])-1)*100,[2.5,97.5])
    return dict(delta=point,low=lo,high=hi,card0=100*(out[0]-1),card1=100*(out[1]-1),units=count)
def report(model,stats,comp,freeze,diag,caps):
    body=[f'# P0-D · {model} · GSM8K 对齐多请求复测','',
      '普通 RTX 4090，两卡分批，各卡 TP1。固定输出 256 枚，忽略 EOS。题单沿用旧实验，开发 104 题与正式 256 题分开。旧 4090 D 的数值不参与计算。',
      '解码从同批最后一个请求拿到首包开始，计此后实际交付量。绝对吞吐为交付量合计除以卡秒合计。配对效应先算卡内比值，再取两卡等权几何平均。',
      '区间按卡内完整批次配对重采样 10,000 次，所有重复绑定。区间跨零时证据不足。仅满批列排除不完整输入批次，批内后续自然结束造成的并发下降照计。','',
      '## 同题三遍计时','', '| B | 方法 | 解码 tok/s | 含预填充 tok/s | 平均活跃 | 满批轮 % | k | L | 交付/请求/轮 | 墙钟 ms/轮 | 验证填充 % |',
      '|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        if r['stage']!='test' or (r['subset'],r['card'],r['repeat'])!=('all','both','all'):continue
        body.append(f"| {r['B']} | {r['arm']} | "+' | '.join('—' if k in ['k','L'] and r['arm']=='A0' else f"{r[k]:.3f}" for k in ['decode','e2e','active','full_pct','k','L','N','ms','pad_pct'])+' |')
    body+=['','## 严格配对增益','', '| B | 比较 | 增益 % | 95% 区间 | 卡 0 % | 卡 1 % | 完整配对批次 |','|---:|:---|---:|:---|---:|---:|---:|']
    for r in comp:
        if r['metric']=='decode' and r['subset']=='all' and r['stage']=='test':
            body.append(f"| {r['B']} | {r['contrast']} | {r['delta']:+.3f} | [{r['low']:+.3f}, {r['high']:+.3f}] | {r['card0']:+.3f} | {r['card1']:+.3f} | {r['units']} |")
    body+=['','## 资格、容量与边界','',
      'A0 为本批 aligned2 AR，S 为 Snapshot，R 为 ReplaySSM，tau 为逐请求 TAU40。验证按最大所需深度向上选 3/7/11/15 对应的图，按请求遮住无效候选。固定深度每次只加载一档。实际调用、无效查询和按请求的 k 均在明细中保留。',
      '各图的验证含提交耗时和合并率来自独立资格批次。同步耗时可能覆盖此前尚未结束的 GPU 工作，不与其他阶段相加。硬件轮包括调度时已发出但没有最终交付的轮，活跃请求按确有交付计。']
    if freeze:
        body+=['',f"共同可测的复核批量为 {freeze['targets']}，搜索范围至 13。开发集选号依据见 freeze.json。"]
        for b,entry in freeze['scan'].items():body.append(f"- B={b}，Snapshot k={entry['S']['best']}，ReplaySSM k={entry['R']['best']}。")
    failures=collections.Counter(t['state'] for t in caps if t['state']!='pass')
    body+=['',f'未通过或中断的引擎记录共 {sum(failures.values())} 项。分类为 {dict(failures)}。缺测、失败或未形成两卡完整配对的配置不进入主表。','',
       '详见 capacity.csv、diagnostics.csv、rates.csv、effects.csv。交互项为 Replay 的自适应倍率除以 Snapshot 的自适应倍率再减一。按各自最佳固定深度与共同 k=3 分开计算。观测范围内结果不能推至更大批量或独立题集。']
    return '\n'.join(body)+'\n'
def main():
    data=read('batches.csv.gz');cap=read('capacity.csv');records=read('requests.csv.gz')
    check(data,records);model=data[0]['model']
    by=collections.defaultdict(list)
    for r in data:by[r['stage'],n(r,'B'),r['arm']].append(r)
    good={(s,b,a):v for (s,b,a),v in by.items() if s!='qual' and complete(v,s,b)}
    freeze=json.loads((here/'freeze.json').read_bytes()) if (here/'freeze.json').exists() else None
    if freeze:
        for b,res in freeze['scan'].items():
            for a,d in res.items():
                c={i:good['dev',int(b),a+str(i)] for i in range(1,16) if ('dev',int(b),a+str(i)) in good}
                count={str(i):[total(y,'decode_n'),total(y,'decode_ns')] for i,y in c.items()}
                assert count==d['n_and_ns']
                assert max(c,key=lambda i:total(c[i],'decode_n')/total(c[i],'decode_ns'),default=None)==d['best']
    stats=[];comp=[];diags=[];rng=np.random.Generator(np.random.PCG64(446))
    for (s,b,a),v in sorted(by.items()):
        if s=='qual':
            for card in (0,1):
                h=[z for z in v if n(z,'gpu')==card]
                if not h:continue
                q=total(h,'hardware_rounds')
                t=collections.Counter()
                for z in h:t.update(json.loads(z['times']))
                diags.append(dict(B=b,arm=a,card=card,rounds=q,
                    verify_with_commit_ms=t['verify_commit']/q,commit_ms=t['commit']/q,
                    proposal_ms=t['proposal']/q,extend_ms=t['extend']/q,
                    merge_pct=100*total(h,'merges')/max(1,total(h,'checks')) if a.startswith('R') else '',
                    mixed_flush=total(h,'mixed_flush'),mixed_depth=total(h,'mixed_k')))
            continue
        if (s,b,a) not in good:continue
        for subset in ['all','full']:
            full=[x for x in v if subset=='all' or n(x,'initial')==b]
            for card in ['both',0,1]:
                for rep in ['all',0,1,2] if s=='test' else ['all']:
                    z=[x for x in full if (card=='both' or n(x,'gpu')==card) and (rep=='all' or n(x,'rep')==rep)]
                    stats.append(dict(stage=s,B=b,arm=a,card=card,repeat=rep,subset=subset,**summary(z)))
    for s,b in sorted({(s,b) for s,b,a in good}):
        v={a:x for (stage,bs,a),x in good.items() if (stage,bs)==(s,b)}
        want={f'R{k}/S{k}':['R'+str(k),'S'+str(k)] for k in range(1,16)}
        if s=='test' and freeze and b in freeze['targets']:
            for name,pair in [('best',[str(freeze['scan'][str(b)][a]['best']) for a in ('S','R')]),('common3',['3','3'])]:
                sf,rf='S'+pair[0],'R'+pair[1]
                want[name+' S-TAU/S-Fixed']=['Stau',sf];want[name+' R-TAU/R-Fixed']=['Rtau',rf]
                want[name+' interaction']=['Rtau',rf,'Stau',sf]
                want[name+' R-TAU/S-TAU']=['Rtau','Stau']
        for name,arms in want.items():
            if not all(a in v for a in arms):continue
            for subset in ['all','full']:
                x=[[r for r in v[a] if subset=='all' or n(r,'initial')==b] for a in arms]
                for metric in ['decode','e2e']:
                    p=paired(x,metric,rng)
                    ps=[paired(x,metric,rng,r) for r in range(3)] if s=='test' else ['','','']
                    comp.append(dict(stage=s,B=b,contrast=name,subset=subset,metric=metric,**p,rep1=ps[0],rep2=ps[1],rep3=ps[2]))
    save('rates.csv',rows(stats));save('effects.csv',rows(comp));save('diagnostics.csv',rows(diags))
    save('REPORT.md',report(model,stats,comp,freeze,diags,cap))
    print(model,'PASS',len(data),'batches',len(records),'requests',len(stats),'rates',len(comp),'effects')
if __name__=='__main__':main()

