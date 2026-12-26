"""Local cross-check on the signed-off public archive only. Run in a separate review directory."""
import sys,math,csv,itertools as it
from pathlib import Path
from collections import Counter,defaultdict
P=Path(sys.argv[1])
def rows(name):
    with (P/(name+'.csv')).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))
def equal(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-9),(x,y)
jobs=rows("jobs")
req=rows("requests")
models=['9B','4B']
tasks=["MT","GSM","HE","8K","32K"]
weights=[.25,.25,.25,.125,.125]
ar,fixed,dv,spec,svip,owo,b15,tau,b4=methods=["ar","fixed","dv","specpp","svip-tuned","owo","ucbspec","linearTau11","ucb4"]
names=["AR","Best Fixed (dev)","Draft & Verify","SpecDec++","SVIP","OWO","BanditSpec-15","TAU40 (Ours)","BanditSpec-4"]
name=dict(zip(methods,names))
name2={**name,tau:"TAU40",b4:"B4",b15:"B15",fixed:"Fixed"}
groups=defaultdict(list)
paired=defaultdict(list)
assert len(req)==len(jobs)==len(set(x['job_id'] for x in req))==8064
for j,r in zip(jobs,req):
    assert all(r[k]==v for k,v in j.items()) and r['ids_equal']==r['fresh']=='1'
    m,d,g,a=r['model'],r['dataset'],r['gpu'],r['method']
    if a.startswith("fixed"): a=fixed
    groups[m,d,g,a].append(r)
    paired[m,d,r['unit'],r['turn']].append(r)
assert len(paired)==896
assert all(len(a)==9 and len({(r['input_tokens'],r['output_tokens'],r['stop'],r['gpu']) for r in a})==1 for a in paired.values())
assert all(len(a)==n for n,a in [(16 if d in tasks[-2:] else 64,x) for (m,d,g,a),x in groups.items()])
assert len(groups)==180
pergpu={(r['model'],r['dataset'],r['gpu'],r['arm'],r['metric']):r for r in rows('per_gpu')}
rates={(r['model'],r['dataset'],r['arm'],r['metric']):r for r in rows('rates')+rows('macro')}
cmp={(r['model'],r['dataset'],r['baseline'],r['metric']):r for r in rows('comparisons')}
band={(r['model'],r['dataset'],r['metric']):r for r in rows('bandit')}
clocks={'decode':('decode_tokens','decode_seconds'),'e2e':('output_tokens','seconds')}
v={}
for m,d,a,c in it.product(models,tasks,methods,clocks):
    totals=[0,0]
    for g in '01':
        r=groups[m,d,g,a]
        nums=[math.fsum(float(x[k]) for x in r) for k in clocks[c]]
        totals=[x+y for x,y in zip(nums,totals)]
        rate=v[m,d,g,a,c]=nums[0]/nums[1]
        equal(rate,pergpu[m,d,g,a,c]['tps'])
        equal(rate/v[m,d,g,ar,c],pergpu[m,d,g,a,c]['xAR'])
    equal(totals[0]/totals[1],rates[m,d,a,c]['tps'])
for m,a,c in it.product(models,methods,clocks):
    for g in '01':
        v[m,'Mean',g,a,c]=math.prod((v[m,d,g,a,c]/v[m,d,g,ar,c])**w for d,w in zip(tasks,weights))
def rel(m,d,a,b,c):
    ds=[v[m,d,g,a,c]/v[m,d,g,b,c] for g in '01']
    return [100*(x-1) for x in [math.sqrt(math.prod(ds)),*ds]]
for m,d,a,c in it.product(models,tasks+['Mean'],methods,clocks):
    equal(1+rel(m,d,a,ar,c)[0]/100,rates[m,d,a,c]['paired_xAR'])
    if a!=tau: equal(rel(m,d,tau,a,c)[0],cmp[m,d,a,c]['TAU40_gain_pct'])
    equal(rel(m,d,b4,b15,c)[0],band[m,d,c]['B4_vs_B15_pct'])
for key,arms,fn in [('main',methods[:-1],'TAU40_Main_Eight.tex'),('supp',[fixed,b15,b4,tau],'TAU40_Bandit_Fairness.tex')]:
    for m,c in it.product(models,clocks):
        fragment=(P/f'{key}_{c}_{m}.tex').read_text()
        documents=[(P/'paper.tex').read_text(), fragment]
        if c=='decode': documents.append((P/fn).read_text())
        prev=-1
        for a in arms:
            cells=[]
            for d in tasks+['Mean']:
                r=rates[m,d,a,c]
                x=r['paired_xAR']
                cell=f'{float(x):.3f}'+r'$\times$'
                if d!='Mean':cell=f"{float(r['tps']):.3f} ("+cell+")"
                col='tps' if d!='Mean' else 'paired_xAR'
                if float(r[col])==max(float(rates[m,d,z,c][col])for z in arms):cell=r'\textbf{'+cell+'}'
                cells.append(cell)
            line=' & '.join([name[a].replace('&',r'\&')]+cells)+r' \\'
            assert all(line in doc for doc in documents),line
            assert fragment.index(line)>prev
            prev=fragment.index(line)
        assert fragment.count(r'\textbf{')==6
expl=defaultdict(lambda:[0]*4)
for r in rows("depth"):
    a,m,d=r['arm'],r['model'],r['dataset']
    if a not in [b4,b15]:continue
    cap=4 if a==b4 else 15
    for g in '01':
        rs=[int(x['rounds']) for x in groups[m,d,g,a]]
        for lab in [d,'合计']:
            v0=expl[m,lab,a]
            for i,x in enumerate([sum(min(cap,n) for n in rs),sum(rs),sum(n<=cap for n in rs),len(rs)]):v0[i]+=x
    t,n,h,j=expl[m,d,a]
    equal(t/n*100,r['init_pct'])
    assert int(r['requests_no_ucb'])==h
notes=['# GDN 正式复测补充核对','','两张普通 RTX 4090，各自 TP1，batch 1。MT-Bench 以一场双轮对话为一个样本。前三项均限 1,024 枚，SPEED 高熵 open_books 两档均限 4,096 枚。全部是同一冻结题单的复测。','','共 8,064 条唯一计时，896 个同卡配对块，每块含新测 AR 及八个投机组。每个模型每种方法 448 条。绝对吞吐按交付量与耗时分别求和后相除。配对倍率用两卡同题汇总比值的几何平均。四基准等权，SPEED 的两档各占八分之一。','',
'区间采用 50,000 次按题配对、在卡及相应题型或长度组内分层重采样。TAU40 对 Fixed 的十个分任务解码比较采用 Bonferroni 同时校正，区间为 99.5%。其他区间为描述性 95%。单题仅计时一次，区间不衡量重复跑同一题的波动。','']
dnames=dict(zip(tasks+['Mean'],['MT-Bench','GSM8K','HumanEval','SPEED 8K','SPEED 32K','四基准等权']))
details=[]
for c,m in it.product(clocks,models):
    notes+=['## '+m+' · '+('纯解码' if c=='decode' else '端到端'),'','|任务|候选 / 对照|收益 %|区间 %|卡 0 %|卡 1 %|判断|','|---|---|---:|---:|---:|---:|---|']
    for d in ['Mean']+tasks:
        for a,b in [(tau,fixed),(tau,owo),(tau,b15),(tau,b4),(b4,b15)]:
            winner,s0,s1=rel(m,d,a,b,c)
            row=cmp[m,d,b,c] if a==tau else band[m,d,c]
            suff='995' if c=='decode' and b==fixed and d!='Mean' else '95'
            l,h=[float(row[k+suff])for k in ['lo','hi']]
            sign='正向' if l>0 else '负向' if h<0 else '证据不足'
            label=name2[a]+' / '+name2[b]
            notes+=[f'|{dnames[d]}|{label}|{winner:+.3f}|[{l:+.3f}, {h:+.3f}]|{s0:+.3f}|{s1:+.3f}|{sign}|']
            details.append((m,d,c,a,b,winner,float('0.'+suff),l,h,s0,s1))
    notes+=['']
notes+=['## BanditSpec 冷启动','','每次请求都从最短深度开始逐档探索，再使用 UCB 选择。分母为产生交付的轮数。冷启动和可选深度范围同时变化，这组比较无法单独识别任一因素的因果效应。','','|模型|任务|候选范围|探索轮 / 总轮|探索占比|未进入后续 UCB 的请求|','|---|---|---|---:|---:|---:|']
for m,d,a in it.product(models,['合计']+tasks,[b15,b4]):
    t,n,h,j=expl[m,d,a]
    notes+=[f'|{m}|{dnames.get(d,d)}|{name[a]}|{t:,} / {n:,}|{100*t/n:.3f}%|{h} / {j}|']
notes+=['','已独立核对队列、逐方法覆盖、每卡及合并吞吐、倍率、两卡方向、探索数、两种时间口径的表格顺序与最快项标记。原始回执逐 token 和策略动作检查由服务器端执行，公开的时钟与轨迹复算见结果包中的 recompute.py。']
Path('PAIRED.zh.md').write_text('\n'.join(notes)+'\n',encoding='utf8')
with open('paired_by_card.csv','w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow('model,dataset,metric,arm,base,gain_pct,coverage,lo,hi,gpu0_pct,gpu1_pct'.split(','));w.writerows(details)
print('PASS 8064 paired records, pooled throughput, macro ratios, UCB and all LaTeX numbers and highlights')

