from pathlib import Path
import csv
root=Path(__file__).resolve().parent
get=lambda f: list(csv.DictReader((root.parent/'received'/'DL1536_Results'/(f+'.csv')).open()))
tbl=get('table2')
d=get('by_workload')
def num(r,k):return f"{float(r[k]):+.3f}"
def ci(r):return '$['+num(r,'lo95')+', '+num(r,'hi95')+']$'
s=r"""\begin{table*}[t]
\centering
\caption{\textbf{DraftLatch component ablations.} Changes in percent relative to the denominator. Each workload receives equal weight. Intervals are paired 95\% bootstrap intervals for decoding throughput. S5, Step and DL denote Static-5, Stepwise and DraftLatch.}
\label{tab:dl_ablation}
\small
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.18}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}
\toprule
Model & Contrast & Tokens/round & ms/round & Calls/1k & Decode & 95\% CI & E2E \\
\midrule
"""
for i,r in enumerate(tbl):
    if i==3:s+=r'\midrule'+'\n'
    s+=' & '.join([r['model'] if i%3==0 else '',r['contrast']]+['$'+num(r,x)+'$' for x in ('output','time','calls','decode')]+[ci(r),'$'+num(r,'e2e')+'$'])+r' \\'+'\n'
s+=r"""\bottomrule
\end{tabular*}
\end{table*}
"""
(root/'Table2.tex').write_text(s)
t=r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Workload & 9B gain & 9B 95\% CI & 4B gain & 4B 95\% CI\\
\midrule
"""
for key,name in [('MT','MT-Bench'),('GSM','GSM8K'),('8K','SPEED-Bench 8K'),('RB','RoleBench'),('AH','Arena-Hard CW')]:
    cols=[name]
    for m in ('9B','4B'):
        r=next(x for x in d if x['dataset']==key and x['model']==m and x['contrast']=='DL / Step')
        cols+=['$'+num(r,'decode')+'$',ci(r)]
    t+=' & '.join(cols)+r' \\'+'\n'
(root/'workloads.tex').write_text(t+r'\bottomrule'+'\n'+r'\end{tabular*}'+'\n')
