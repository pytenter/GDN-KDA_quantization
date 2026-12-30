"""CPU-only recomputation. Run from the unpacked results folder with python -B score.py."""
from design import *
import numpy as np
from itertools import product
from collections import defaultdict, Counter

def means(z):return np.exp(np.mean(np.log(z),axis=0))
def weights(units,strata,rng,N):
    A=np.zeros((N+1,len(units)),np.float64);A[0]=1
    for v in sorted(set(strata)):
        mask=np.flatnonzero(np.asarray(strata)==v)
        A[1:,mask]=rng.multinomial(len(mask),[1./len(mask)]*len(mask),size=N)
    return A
def ci(arr,n=1):
    assert np.isfinite(arr).all()
    return tuple(map(float,np.percentile(arr[1:],[2.5/n,100-2.5/n])))
def derive(allrows,N=B):
    rng=np.random.default_rng(446)
    idx=defaultdict(list)
    for j in allrows:
        idx[j['model'],j['dataset'],j['stage']].append(j)
    rates=[];effects=[];cost=[];percard=[];trajectory=[]
    contrasts=[('K15',a) for a in ('fixed','cap4','cap5','cap8','cap12','single104','rawU','raw2','eq7','NoOLS')]+[
        ('refit15','refit1'),('jointOLS','jointNo'),('jointOLS','K15'),('jointOLS','joint1'),('raw2','single104'),('eq7','raw2')]
    for m,d in product(MODELS,SPEED):
        block=idx[m,d,'main']; by={(j['key'],j['arm']):j for j in block}
        units=sorted({j['key'] for j in block});arms=['ar']+[normal(x) for x in MAIN]
        assert len(units)==32 and len(block)==len(by)==32*len(arms)
        table={}; base=dict(model=m,dataset=d)
        assert all(int(x['gpu'])==PHYSICAL[m] for x in block)
        for g in ('0','1'):
            ids=[u for u in units if str(by[u,'ar']['shard'])==g]
            strata=[by[u,'ar']['stratum'] for u in ids]
            assert len(ids)==16 and sorted(Counter(strata).values())==[4]*4
            W=weights(ids,strata,rng,N)
            for a in arms:
                vals=np.array([[float(by[u,a][k]) for k in ('decode','seconds','total')] for u in ids])
                x,y,z=(W@vals).T
                assert np.all(y>0) and np.all(z>0) and np.all(x>0)
                table[g,a]=x/y,(x+16)/z
                percard.append(dict(**base,gpu=PHYSICAL[m],shard=g,arm=a,tok_s=x[0]/y[0],e2e=(x[0]+16)/z[0]))
        for a in arms:
            batch=[by[u,a] for u in units]
            def s(k):return sum(float(x[k]) for x in batch)
            R=s('rounds');tok=s('decode')
            vals=dict(**base,gpu=PHYSICAL[m],arm=a,n=len(units),decode=tok/s('seconds'),e2e=(tok+32)/s('total'),rounds=int(R))
            for col,k,mult in [('avg_k','proposed',1),('out_per_round','decode',1),('ms_round','seconds',1e3),('wait_us','sync_us',1),('switch_us','switch_us',1)]:
                vals[col]=mult*s(k)/R if R else ''
            vals['calls_per_1k']=s('calls')*1000/tok
            for z in ('8','12','15'):
                for name,den in [('ge',R),('out',tok),('tail',tok)]:
                    vals[name+z+'_pct']=100*s(name+z)/den if R else ''
            vals['forced_cap_pct']=100*s('forced_cap')/R if R else ''
            rates.append(vals)
        for a,b in contrasts:
            vals=dict(**base,gpu=PHYSICAL[m],numerator=a,denominator=b)
            for k,metric in enumerate(['decode','e2e']):
                vs=[table[g,a][k]/table[g,b][k] for g in ('0','1')]
                v=(means(vs)-1)*100
                vals[metric+'_pct']=v[0];vals[metric+'_lo'],vals[metric+'_hi']=ci(v)
                vals[metric+'_lo_adj'],vals[metric+'_hi_adj']=ci(v,4*len(contrasts))
                for g in range(2):vals[metric+'_shard'+str(g)]=100*(vs[g][0]-1)
            effects.append(vals)
            trajectory.append(dict(**base,arm_a=a,arm_b=b,same_path=sum(by[u,a]['trajectory']==by[u,b]['trajectory'] for u in units),requests=32))
        ds=[r for r in idx[m,d,'cost'] if r['arm']!='ar']
        trace=idx[m,d,'profile']
        assert len(ds)==256 and len(trace)==32
        ids=sorted({r['key'] for r in ds})
        assert len(ids)==8
        meta={r['key']:str(r['shard'])+r['stratum'] for r in ds}
        assert sorted(Counter(meta.values()).values())==[2]*4
        W=weights(ids,[meta[u] for u in ids],rng,N)
        for k in KS:
            objs={(x['key'],x['method'][:-len(str(k))],int(x['rep'])):x for x in ds+trace if x['method'].endswith(str(k))}
            assert len(objs)==8*9
            for u in ids:
                assert len({(x['trajectory'],int(x['verify'])) for (v,_,_),x in objs.items() if v==u})==1
            def col(a,key,reps=(0,1)):
                return np.array([sum(float(objs[u,a,r][key]) for r in reps) for u in ids])
            V=col('read','verify')
            assert V.sum()>0 and np.all(W@V>0)
            out=dict(**base,gpu=PHYSICAL[m],k=k,n=8,verifies=int(V.sum()))
            for a,b,label in [('feat','lock','feature'),('device','feat','predict'),('read','device','readback'),('read','lock','all')]:
                arr=1.e6*(W@(col(a,'seconds')-col(b,'seconds')))/(W@V)
                out[label+'_us']=arr[0]
                out[label+'_lo'],out[label+'_hi']=ci(arr)
                if label=='all':
                    out['all_lo_adj'],out['all_hi_adj']=ci(arr,16)
                    for g in [0,1]:
                        ix=[i for i,u in enumerate(ids) if meta[u][0]==str(g)]
                        out['shard'+str(g)]=1.e6*(col(a,'seconds')-col(b,'seconds'))[ix].sum()/V[ix].sum()
            assert abs(sum(out[t+'_us'] for t in ('feature','predict','readback'))-out['all_us'])<1e-5
            out['overlap_wait_delta_us']=(col('read','sync_us')-col('lock','sync_us')).sum()/V.sum()
            out['profile_rounds']=int(col('trace','rounds',(0,)).sum())
            for key in ('last_feature','last_predict','host_feat','host_pred','host_wait','switch_us'):
                out['trace_'+key+'_us']=col('trace',key,(0,)).sum()/out['profile_rounds']
            cost.append(out)
    return {'rates':rates,'paired':effects,'stages':cost,'per_gpu':percard,'trajectory':trajectory}
def render(o):
    t=['# DraftLatch 双卡补测','',
        'Qwen3.5，单请求贪心，原始测量的部署设置与数据来源见 run_info.json。主表复用原 SPEED-Bench 高熵题单。诊断与主表分开。每格按输入配对，9B 固定物理 GPU 0，4B 固定物理 GPU 1。同一模型的两个原题组按组内吞吐比等权几何平均，不能检验同模型跨卡方向。正号表示分子更快。','',
        '## P0-1 和 P0-2 · 解码速率及受控开销实验','',
        '绝对速度为同模型同卡两个题组合计解码 token / 总解码秒。每次测量同卡对比，绝对值直接相除可能不同于报告的相对收益。','',
        '|模型|长度|方法|tok/s|端到端 tok/s|平均 k|深度 ≥8 的轮次 %|深度 ≥12 的轮次 %|深度 15 的轮次 %|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    def num(x):return '—' if x=='' else f'{x:.3f}'
    for v in o['rates']:
        t.append('|{model}|{dataset}|{arm}|'.format(**v)+'|'.join(num(v[k]) for k in ['decode','e2e','avg_k','ge8_pct','ge12_pct','ge15_pct'])+'|')
    t+=['','## 配对吞吐增益（%）','','分层配对 bootstrap 50,000 次，seed 446。末列为本表 64 个解码比较的 Bonferroni 同时区间。区间跨零时无法确认方向。端到端结果、分题组结果和逐轮分解见 CSV。','',
         '|模型|长度|分子 / 分母|点估计|95% 区间|校正区间|','|---|---|---|---:|---:|---:|']
    for v in o['paired']:
        t.append('|{model}|{dataset}|{numerator} / {denominator}|{decode_pct:+.3f}|[{decode_lo:+.3f}, {decode_hi:+.3f}]|[{decode_lo_adj:+.3f}, {decode_hi_adj:+.3f}]|'.format(**v))
    t+=['','## P0-3 · 固定轨迹下末次评估的增量（μs / 验证轮）','',
        '每格 8 道开发题，四种路径同题正反顺序各一遍。前三项为逐级增加操作的墙钟差，可能为负。READ 与 DEVICE 之差含上游在途工作和损失的重叠。GPU event 与主机读回区间单独采集，彼此可能重叠，禁止相加。','',
        '|模型|长度|k|提取|预测及决策|读回|总计|总计 95% 区间|GPU 提取|GPU 预测|主机等待|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in o['stages']:
        t.append('|{model}|{dataset}|{k}|{feature_us:.3f}|{predict_us:.3f}|{readback_us:.3f}|{all_us:.3f}|[{all_lo:.3f}, {all_hi:.3f}]|{trace_last_feature_us:.3f}|{trace_last_predict_us:.3f}|{trace_host_wait_us:.3f}|'.format(**v))
    t+=['','## 解读边界','','K15 / cap5 和 K15 / cap8 回答允许深投机的边际收益。K15 / single104 使用原权重切片。refit15 / refit1 使用同一批开发前缀重新拟合。jointOLS / jointNo 在一次图回放中完成特征与预测，仍保留主机决策。主测每题每方法一遍，区间主要反映题间差异。程序不以结果方向决定是否保留样本。']
    return ('\n'.join(t)+'\n').encode()
def latex(o):
    t=[r'% Requires booktabs. Each table reports quantities for the four model-context combinations.']
    for title,key in [('Decoding throughput (tokens/s)','decode'),('End-to-end throughput (tokens/s)','e2e')]:
        t.extend([r'\begin{tabular}{lrrrr}',r'\toprule',r'\multicolumn{5}{c}{'+title+r'}\\',r'Method & 9B 8K & 9B 32K & 4B 8K & 4B 32K \\',r'\midrule'])
        for a in ['ar']+[normal(x) for x in MAIN]:
            t.append(a+' & '+' & '.join(f"{r[key]:.3f}" for r in o['rates'] if r['arm']==a)+r' \\')
        t.extend([r'\bottomrule',r'\end{tabular}',r'\par\medskip'])
    t+= [r'\begin{tabular}{llrrrrr}',r'\toprule',r'Model & Input & $k$ & Feature & Policy & Read & Total \\',r'\midrule',r'% Incremental wall time, microseconds per verification']
    for r in o['stages']:t.append('{model} & {dataset} & {k} & {feature_us:.3f} & {predict_us:.3f} & {readback_us:.3f} & {all_us:.3f}'.format(**r)+r' \\')
    return ('\n'.join(t+[r'\bottomrule',r'\end{tabular}'])+'\n').encode()
def compute(folder):
    data=rows(folder/'requests.csv')
    jobs=list(inventory(False))
    assert len(data)==len(jobs)==3624
    expected={j['job_id']:j for j in jobs}
    assert len(expected)==len(data)
    for x in data:
        j=expected.pop(x['job_id'])
        assert all(str(v)==x[k] for k,v in j.items()) and x['arm']==normal(x['method'])
    o=derive(data)
    for k,v in o.items():save(folder/(k+'.csv'),csvb(v))
    save(folder/'REPORT.zh.md',render(o));save(folder/'tables.tex',latex(o))
    print('PASS 3624 receipts, 64 contrasts and 16 latency rows')
if __name__=='__main__':
    assert __debug__
    compute(HERE)

