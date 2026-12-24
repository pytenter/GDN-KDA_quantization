"""Build the short, English booktabs report from audited releases. No private files required."""
from pathlib import Path
import sys,csv
R=Path(sys.argv[1]);dest=R/'output/pdf';dest.mkdir(exist_ok=True,parents=True)
read=lambda p:list(csv.DictReader(p.open()))
def get(base,path,key):
 return {tuple(x[i]for i in key.split()):x for x in read(R/base/path)}
r=['first','repeat']
t=[get(a,'public/stats/rates.csv','model dataset arm')for a in r]
d=[get(a,'public/stats/effects.csv','model dataset metric baseline')for a in r]
v=[get(a,'vs_cv.csv','model dataset metric method')for a in r]
q=[get(a,'public/diagnostics.csv','model dataset arm') for a in r]
cv='Fixed-CV1-8';tau='linearTau11'
mnames={'linearTau11':'TAU40',cv:'Fixed-CV','svip-tuned':'SVIP','svip-h16':'S-fast','v3':'Utility-V3','ar':'AR','specpp':'SpecDec++','dv':r'Draft \& Verify'}
mnames.update({'fixed'+str(i):'Fixed-'+str(i) for i in range(1,9)})
keys=[(m,n)for m in ['9B','4B']for n in ['MT','GSM','HE']]
labels=[m+' '+n for m,n in keys]
methods=['ar']+['fixed'+str(i)for i in range(1,9)]+[cv,'dv','specpp','svip-tuned','svip-h16','v3',tau]
fmt=lambda v:f'{float(v):.3f}'
gain=lambda v:f'{float(v):+.3f}'
def ci(x):return gain(x['gain_pct'])+' ['+fmt(x['lo95'])+', '+fmt(x['hi95'])+']'
pages=[]
def note(txt):pages.append(r'{\small\color{muted}'+txt+r'\par}')
def header(title,sub):
 if pages:pages.append(r'\newpage')
 pages.append(r'{\color{ink}\fontsize{20}{24}\selectfont\bfseries '+title+r'\par}\vspace{4pt}')
 note(sub)
def table(title,head,body):
 def line(row):return ' & '.join(row)+r' \\'
 pages.extend([r'\par\vspace{9pt}{\bfseries\color{accent}'+title+r'\par}\vspace{3pt}',r'\begingroup\small\setlength{\tabcolsep}{3.5pt}',r'\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}'+'r'*(len(head)-1)+r'@{}}',r'\toprule',line(head),r'\midrule'])
 for ix,y in enumerate(body):
  if y[0]=='TAU40':y=[r'\textbf{'+z+'}'for z in y]
  pages.append(line(y))
 pages.extend([r'\bottomrule',r'\end{tabular*}\par\endgroup\vspace{4pt}'])
header('TAU40 across three short-input tasks','Two runs on the same two RTX 4090 GPUs. Each run contains 2,880 requests. Each question stays on its original GPU. MT is MT-Bench, GSM is GSM8K and HE is HumanEval.')
for ix,met in enumerate(['decode','e2e']):
 rows=[]
 for lab,(m,n) in zip(labels,keys):
  rows.append([lab]+[y for j in range(2) for y in [fmt(t[j][m,n,tau][met+'_tps']),ci(d[j][m,n,met,cv])]])
 table(str(ix+1)+'. '+['Decode','End-to-end'][ix]+' throughput and gain over Fixed-CV',['Task','Run 1 tok/s','Gain [95\\% CI]','Run 2 tok/s','Gain [95\\% CI]'],rows)
note(r'Throughput pools delivered tokens and seconds. Gains use the geometric mean of two within-device ratios. Intervals in percent use 10,000 paired, stratified resamples with fixed-depth selection repeated in each draw.')
table('3. Decode gain over Fixed-CV in the repeat run (percent)',['Method']+labels,[[mnames[u]]+[gain(v[1][m,n,'decode',u]['gain_pct'])for m,n in keys] for u in methods[10:]])
table('4. Native depths chosen for each held-out fold',['Task','Run 1, folds 0--3','Run 2, folds 0--3'],[[lab]+[v[j][m,n,'decode',tau]['cv_k'].replace(' ',r'\quad ') for j in range(2)]for lab,(m,n)in zip(labels,keys)])
note('Each run chooses among native depths 1 to 8 on the other three folds. A choice of 8 reaches the search boundary. Repeated timings on the same questions do not increase the number of independent subjects.')
for j in [0,1]:
 header('Throughput by method, run '+str(j+1),'Each cell covers 32 requests. MT groups the two turns in each of 16 conversations. The upper limit is 1,024 output tokens per turn, with natural EOS.')
 for k,met in enumerate(['decode','e2e']):
  table(str(5+2*j+k)+'. '+['Decode after first token','End-to-end including prefill'][k]+' (tok/s)',['Method']+labels,[[mnames[u]]+[fmt(t[j][m,n,u][met+'_tps'])for m,n in keys]for u in methods])
 note('Fixed-CV reuses measured native requests. The AR reference runs before the speculative methods. All methods use the same input and deliver the same token sequence for each request.')
for j in [0,1]:
 header('Paired gains, run '+str(j+1),'TAU40 relative to each reference. Values are percent gains with unadjusted two-sided 95\\% intervals. A negative value favors the reference. The two clocks use the same selected depth.')
 for ix,u in enumerate(['svip-tuned','svip-h16','v3']):
  table(str(9+3*j+ix)+'. TAU40 relative to '+mnames[u],['Task','Decode [95\\% CI]','End-to-end [95\\% CI]','Decode W/T/L'],[[lab]+[ci(d[j][m,n,c,u])for c in ['decode','e2e']]+['/'.join(d[j][m,n,'decode',u][z]for z in ['wins','ties','losses'])]for lab,(m,n)in zip(labels,keys)])
 note('Wins, ties and losses compare paired decode times at identical output length. A conversation counts once. The tasks measure speed only. No generated code was executed.')
header('Delivery and round cost','Repeat run. Each round below emits at least one token. Time includes decision and verification costs, measured from the request stream. Lower round time alone need not raise throughput.')
for i,col in enumerate(['mean_k','delivered','ms_round']):
 table(str(15+i)+'. '+['Mean proposed depth','Delivered tokens per emitting round','Decode milliseconds per emitting round'][i],['Method']+labels,[[mnames[u]]+[fmt(q[1][m,n,u][col]) for m,n in keys]for u in methods[9:]])
note('All speculative methods use one native draft chain, BF16 KV, FP32 recurrent state, 32 ReplaySSM slots and 32-way Split-KV. The short-input pilot uses the frozen speed8 setting without retraining or task-specific tuning.')
(dest/'comparison-tables.tex').write_text('\n'.join(pages)+'\n')
