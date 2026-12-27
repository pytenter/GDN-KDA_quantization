"""Recompute the aggregate quality tables from de-identified paired scores."""
import collections,csv,hashlib,io,json,sys,math
from pathlib import Path
import numpy as np
ARMS=['A0','A1','Fixed','TAU40']
MODELS=['9B','4B']
N={'GSM':1319,'HE':164}
TASK={'GSM':'GSM8K','HE':'HumanEval'}
def csvbytes(records):
    w=io.StringIO();c=csv.DictWriter(w,fieldnames=list(records[0]),lineterminator='\n')
    c.writeheader();c.writerows(records)
    return w.getvalue().encode()
def fmt(x):return f'{x:.3f}'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def calculate(rows,datasets=('GSM','HE')):
    index={}
    for x in rows:
        k=x['model'],x['dataset'],x['key'],x['arm']
        assert int(x['gpu'])=={'9B':0,'4B':1}[x['model']] and int(x['limit'])==2048
        assert x['method']=={'A0':'ar','A1':'ar','Fixed':'fixed'+str(5 if x['dataset']=='GSM' else (8 if x['model']=='9B' else 7)),'TAU40':'linearTau11'}[x['arm']]
        assert k not in index and x['arm'] in ARMS and int(x['correct']) in (0,1)
        assert int(x['output_tokens'])==int(x['decode_tokens'])+1 and 1<=int(x['output_tokens'])<=2048
        assert x['stop'] in ('length','stop') and (x['stop']!='length' or int(x['output_tokens'])==2048)
        assert 0<float(x['decode_seconds'])<float(x['seconds']) and math.isfinite(float(x['seconds']))
        index[k]=x
    assert len(index)==sum(N[d] for d in datasets)*8
    stats=[];pairs=[]
    for m in MODELS:
        for d in datasets:
            n=N[d];prefix='GSM-' if d=='GSM' else 'HE-HumanEval_'
            g={a:[index[m,d,prefix+str(i),a] for i in range(n)] for a in ARMS}
            for tup in zip(*g.values()):
                assert len({x['input_sha256'] for x in tup})==1
                for field in ('output_sha256','output_tokens','stop','correct','parse'):
                    assert len({str(x[field]) for x in tup[1:]})==1
                if tup[0]['output_sha256']==tup[1]['output_sha256']:assert int(tup[0]['correct'])==int(tup[1]['correct'])
            for arm,v in g.items():
                hit=sum(int(x['correct']) for x in v)
                def total(k):return math.fsum(float(x[k]) for x in v)
                same=sum((x['stop'],x['output_sha256'],x['output_tokens'])==(y['stop'],y['output_sha256'],y['output_tokens']) for x,y in zip(v,g['A1']))
                clipped=sum(x['stop']=='length' for x in v)
                stats.append(dict(model=m,gpu={'9B':0,'4B':1}[m],task=TASK[d],arm=arm,n=n,correct=hit,score_pct=fmt(100*hit/n),
                 equal_to_A1=same,equal_pct=fmt(100*same/n),mean_tokens=fmt(total('output_tokens')/n),
                 eos_pct=fmt(100*(1-clipped/n)),cap_pct=fmt(100*clipped/n),clipped=clipped,
                 unparsed_or_invalid=sum(x['parse'] in ('syntax','empty','unparsed') for x in v),
                 decode_tok_s=fmt(total('decode_tokens')/total('decode_seconds')),e2e_tok_s=fmt(total('output_tokens')/total('seconds'))))
            tab=collections.Counter((int(x['correct']),int(y['correct'])) for x,y in zip(g['A0'],g['A1']))
            loss=tab[1,0];gain=tab[0,1];disc=loss+gain
            rng=np.random.default_rng(446+MODELS.index(m)*10+int(d=='HE'))
            sample=rng.multinomial(n,[gain/n,loss/n,1-disc/n],size=50000)
            lo,hi=np.quantile((sample[:,0]-sample[:,1])*100/n,[.025,.975])
            exact=min(1.,2*sum(math.comb(disc,i) for i in range(min(loss,gain)+1))/2**disc)
            pairs.append(dict(model=m,task=TASK[d],n=n,both_right=tab[1,1],both_wrong=tab[0,0],
              A0_only=loss,A1_only=gain,delta_pp=fmt((gain-loss)*100/n),low95_pp=fmt(lo),high95_pp=fmt(hi),
              mcnemar_exact=f'{exact:.6g}',A1_vs_A0_decode_pct=fmt(100*((sum(float(x['decode_tokens']) for x in g['A1'])/sum(float(x['decode_seconds']) for x in g['A1']))/(sum(float(x['decode_tokens']) for x in g['A0'])/sum(float(x['decode_seconds']) for x in g['A0']))-1))))
    return stats,pairs
def render(v,p):
    lines=['# GDN 任务质量核验','','Qwen3.5，GPU 0 跑 9B，GPU 1 跑 4B，各自 TP1、batch 1，严格贪心，关闭思考，自然 EOS，最多 2,048 token。GSM8K 使用数值准确率，HumanEval 使用完整代码聊天提示下的 pass@1。','','|模型|任务|方法|正确 / 总数|得分 %|与 A1 序列一致 %|平均长度|截断 %|解码 tok/s|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in v:lines.append('|{model}|{task}|{arm}|{correct}/{n}|{score_pct}|{equal_pct}|{mean_tokens}|{cap_pct}|{decode_tok_s}|'.format(**r))
    lines+=['','## 数值路径对照','','|模型|任务|仅 A0 正确|仅 A1 正确|A1 − A0 百分点|配对 95% 区间|McNemar p|','|---|---|---:|---:|---:|---:|---:|']
    for r in p:lines.append('|{model}|{task}|{A0_only}|{A1_only}|{delta_pp}|[{low95_pp}, {high95_pp}]|{mcnemar_exact}|'.format(**r))
    lines+=['','A0 保留原始 AR 算子，A1 使用 aligned2。Fixed 与 TAU40 均以 A1 为验证目标。重复输出按同题同文本共享确定性评分。重合题单已有曝光。','',
     '区间用 50,000 次按题配对重采样，逐格报告，未做多重校正。零错配时的零宽区间仅描述当前样本。非显著差异不能证明总体等价。本实验未预设非劣界值。','',
     '两张卡独立运行。生成耗时只用于同模型同卡诊断。GSM8K 取显式答案或末个数值。HumanEval 取首个 Python 代码块或完整回复，直接运行原题测试。截断和解析失败均保留在分母。']
    tex=[r'\documentclass{article}',r'\usepackage[margin=1.6cm]{geometry}',r'\usepackage{booktabs}',r'\pagestyle{empty}',r'\begin{document}',r'\small\centering',r'{\large GDN task quality on Qwen3.5}\par\medskip',r'\begin{tabular}{lllrrrrr}\toprule',r'Model & Task & Method & Correct & Score (\%) & Match A1 (\%) & Tokens & Cap (\%) \\ \midrule']
    for i,r in enumerate(v):
        if i and i%4==0:tex.append(r'\midrule')
        tex.append('{model} & {task} & {arm} & {correct}/{n} & {score_pct} & {equal_pct} & {mean_tokens} & {cap_pct}'.format(**r)+r' \\')
    tex.extend([r'\bottomrule\end{tabular}\par\bigskip',r'\begin{tabular}{llrrrr}\toprule',r'Model & Task & A0 only & A1 only & A1 $-$ A0 (pp) & Paired 95\% CI \\ \midrule'])
    for r in p:tex.append('{model} & {task} & {A0_only} & {A1_only} & {delta_pp} & [{low95_pp}, {high95_pp}]'.format(**r)+r' \\')
    tex.extend([r'\bottomrule\end{tabular}\par\bigskip',r'\begin{minipage}{0.94\linewidth}\footnotesize 9B on GPU 0 and 4B on GPU 1. Greedy decoding, batch size 1, 2,048 tokens maximum. GSM8K numeric accuracy and HumanEval chat pass@1. Match requires identical token IDs, length and stop reason. A0 uses original arithmetic. A1 uses aligned2. Fixed and TAU40 verify against A1. Intervals use 50,000 paired question bootstrap draws. The panel includes previously exposed tasks. No population equivalence is inferred.\end{minipage}',r'\end{document}'])
    return {'summary.csv':csvbytes(v),'paired.csv':csvbytes(p),'REPORT.md':('\n'.join(lines)+'\n').encode(),'paper.tex':('\n'.join(tex)+'\n').encode()}
def verify(folder):
    assert __debug__
    for line in (folder/'CHECKSUMS.sha256').read_text().splitlines():
        sig,name=line.split('  ',1)
        assert Path(name).name==name and sha(folder/name)==sig
    with (folder/'scores.csv').open() as f:rows=list(csv.DictReader(f))
    v,p=calculate(rows)
    for k,data in render(v,p).items():assert (folder/k).read_bytes()==data,k
    print('PASS: independently aggregated',len(rows),'scores and',len(p),'paired comparisons.')
if __name__=='__main__':verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
