"""Render the verified public P0-D tables and figures with pdflatex + TikZ."""
from pathlib import Path
import csv,sys,json,math
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def paper(root):
    rates=read(root/'rates.csv')
    effects=read(root/'effects.csv')
    model=read(root/'capacity.csv')[0]['model']
    tables={(x['stage'],int(x['B']),x['arm']):x for x in rates if x['subset']=='all' and x['card']=='both' and x['repeat']=='all'}
    points=[x for x in effects if x['stage']=='test' and x['metric']=='decode' and x['contrast']=='R3/S3' and x['subset']=='all']
    paper=[r"""\documentclass[10pt]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{tikz,booktabs}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\definecolor{ink}{HTML}{102B48}
\definecolor{curve}{HTML}{007F77}
\definecolor{light}{HTML}{D5DFE5}
\pagestyle{plain}
\setlength{\parindent}{0pt}
\begin{document}\color{ink}
{\large P0-D \quad GDN \quad Qwen3.5-"""+model+r""" \hfill GSM8K \quad RTX 4090}\par
\section*{Fixed depth 3 \quad Paired batch effect}
All 256 prompts have a fixed 256-token continuation. Intervals resample whole batches within device, retaining all three repetitions. The curve shows the equal-card geometric mean of paired decode ratios.\\[1em]
\begin{center}\begin{tikzpicture}[x=1cm,y=1cm,font=\small]"""]
    if points:
        values=[float(x[col]) for x in points for col in ['low','high']]+[0]
        lo=math.floor(min(values))-1;hi=math.ceil(max(values))+1
        y=lambda v:5*(v-lo)/(hi-lo)
        for j in range(6):
            val=lo+j*(hi-lo)/5
            paper.append(r'\draw[light] (0,%s)--(13.6,%s); \node[left] at (0,%s) {%.1f\%%};'%(j,j,j,val))
        paper.append(r'\draw[dashed] (0,%s)--(13.6,%s);'%(y(0),y(0)))
        prev=None
        for z in points:
            x=.6+int(z['B'])*.94; yy=y(float(z['delta']))
            if prev:paper.append(r'\draw[curve,thick] (%s,%s)--(%s,%s);'%(*prev,x,yy))
            paper.append(r'\draw[ink,thick] (%s,%s)--(%s,%s); \fill[curve] (%s,%s) circle (2.7pt); \node[below] at (%s,0){%s};'%(x,y(float(z['low'])),x,y(float(z['high'])),x,yy,x,z['B']))
            prev=x,yy
        paper.append(r'\node at (6.8,-.8) {Initial requests per card};')
    else:paper.append(r'\node {No fully paired configuration};')
    paper+=[r'\end{tikzpicture}\par\medskip',r'\begin{tabular}{rrrrrr}\toprule B & AR & Snapshot & Replay & Gain (\%) & 95\% CI (\%)\\\midrule']
    for z in points:
        b=int(z['B'])
        paper.append(' & '.join([str(b)]+[tables['test',b,a]['decode'] for a in ('A0','S3','R3')]+[z['delta'],'['+z['low']+', '+z['high']+']'])+r'\\')
    paper+=[r'\bottomrule\end{tabular}\end{center}',r'Rates are tokens per second pooled over card-seconds. The ratio is computed separately on each card. Complete and incomplete input batches are included. Negative gains favor Snapshot.']
    if (root/'freeze.json').exists():
        frozen=json.loads((root/'freeze.json').read_bytes())
        paper.append(r'\newpage\section*{Development scan \quad decode throughput}')
        for a,name in [('S','Snapshot'),('R','ReplaySSM')]:
            xvals=[float(v['decode']) for (s,b,t),v in tables.items() if s=='dev' and t.startswith(a)]
            high=max(xvals,default=1.)
            paper.append(r'\subsection*{'+name+r'}\begin{center}\begin{tikzpicture}[x=1.02cm,y=.69cm,font=\scriptsize]')
            for j in range(1,16):paper.append(r'\node at (%s,0) {%s};'%(j,j))
            paper.append(r'\node at (0,0) {B / $k$};')
            for j,b in enumerate(sorted(map(int,frozen['scan'])),1):
                paper.append(r'\node at (0,-%s){%s};'%(j,b))
                for k in range(1,16):
                    row=tables.get(('dev',b,a+str(k)))
                    v=float(row['decode']) if row else 0
                    value=r'\textbf{%.0f}'%v if row and frozen['scan'][str(b)][a]['best']==k else (f'{v:.0f}' if row else '--')
                    paper.append(r'\node[fill=curve!%s!white,minimum width=.96cm,minimum height=.63cm] at (%s,-%s){%s};'%(int(45*v/high),k,j,value))
            paper.append(r'\end{tikzpicture}\end{center}')
        paper.append(r'Heatmap annotations round tok/s for readability. Bold marks the fastest measured depth in each row. Dashes indicate absent cells. Complete values are in rates.csv.')
        paper.append(r'\newpage\section*{Adaptive versus frozen fixed depth}')
        paper.append(r'\begin{center}\begin{tabular}{rlrrrrr}\toprule B & Arm & tok/s & E2E & $k$ & Delivered & Pad (\%)\\\midrule')
        for b in frozen['targets']:
            for a in 'SR':
                for t in [a+str(frozen['scan'][str(b)][a]['best']),a+'tau']:
                    r=tables.get(('test',b,t))
                    if r:paper.append(' & '.join([str(b),t]+[r[u] for u in ['decode','e2e','k','N','pad_pct']])+r'\\')
        paper.append(r'\bottomrule\end{tabular}\par\bigskip\begin{tabular}{rlrrrr}\toprule B & Contrast & Gain (\%) & 95\% CI & GPU 0 & GPU 1\\\midrule')
        for r in effects:
            if r['stage']=='test' and r['metric']=='decode' and r['subset']=='all' and ' ' in r['contrast']:
                paper.append(' & '.join([r['B'],r['contrast'],r['delta'],'['+r['low']+', '+r['high']+']',r['card0'],r['card1']])+r'\\')
        paper.append(r'\bottomrule\end{tabular}\end{center} The interaction divides the adaptive speedup on ReplaySSM by the corresponding speedup on Snapshot. Best uses the frozen depth of each backend. Common3 uses depth three on both.')
    paper.append(r'\end{document}')
    return '\n'.join(paper)+'\n'
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    result=paper(root)
    if '--write' in sys.argv:(root/'paper.tex').write_text(result)
    else:assert result==(root/'paper.tex').read_text()

