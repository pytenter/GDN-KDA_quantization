"""ACL single and double-column figures, regenerated from confirmed measurements."""
from pathlib import Path
from collections import defaultdict
import sys,csv,gzip
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from scan_analysis import csvout
from prepare import read

plt.rcParams.update({'font.size':7.4,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,
 'axes.labelsize':7,'axes.titlesize':8,'axes.titleweight':'bold','legend.fontsize':6.0,'xtick.labelsize':6.6,'ytick.labelsize':6.6,
 'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.21,'grid.linewidth':.48,'axes.linewidth':.65,'lines.linewidth':1.2,
 'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.045})
blue='#19678d';orange='#c7591e';sage='#138476';gray='#696177'
labels=('8K','32K'); bands=('speed8','speed32')
def fetch(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as inp:return list(csv.DictReader(inp))

def figure(path,i,title,fig,rows):
    name=f'fig{i:02d}-{title}'
    csvout(path/(name+'.csv'),rows)
    for ext in ('pdf','png'):
        fig.savefig(path/(name+'.'+ext),dpi=400)
    plt.close(fig)
def group(rows,g,**kw):
    return [r for r in rows if r['group']==g and all(str(r[k])==str(v) for k,v in kw.items())]
def vec(rows,f):return np.array([float(r[f]) if r[f] else np.nan for r in rows])
def twin():
    return plt.subplots(1,2,figsize=(6.72,2.02),layout='constrained')
def make(d,draft):
    data=d/('interim' if draft else 'analysis')
    out=d/('figures-interim' if draft else 'figures');out.mkdir(exist_ok=True)
    if (data/'3-fixed.csv').exists():
        rows=fetch(data/'3-fixed.csv')
        fig,(a,b)=twin()
        for j,(g,name,col) in enumerate(zip(bands,labels,[blue,orange])):
            v=group(rows,g);k=vec(v,'k')
            a.plot(k,vec(v,'tok_s'),'.-',c=col,label=name)
            a.fill_between(k,vec(v,'ci025'),vec(v,'ci975'),alpha=.10,color=col)
            b.plot(k,vec(v,'accept'),'.-',c=col,label=name)
        for ax,t in zip((a,b),('Throughput (token/s)','Accepted drafts per round')):
            ax.set(xticks=range(1,16,2),ylabel=t,xlabel='Draft depth k')
            ax.legend(frameon=False)
        figure(out,1,'fixed-depth',fig,rows)
        rows=fetch(data/'5-oracle.csv')
        fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            v=group(rows,g)
            for f,lab,c in [('fixed','Best fixed',gray),('prompt_oracle','Per request',blue),('round_oracle','Per round',orange)]:
                ax.plot(vec(v,'Kmax'),vec(v,f),'.-',color=c,label=lab)
            ax.set(xticks=[5,7,9,12,15],ylabel='Throughput (token/s)',xlabel='Maximum depth',title=name)
            ax.legend(frameon=False)
        figure(out,2,'oracle',fig,rows)
        rows=[r for r in fetch(data/'6-confidence.csv') if r['given']=='0']
        fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            v=group(rows,g)
            y=np.stack([vec(v,'P'+str(i)) for i in range(4,16)],axis=1)
            ax.grid(False)
            f=ax.imshow(100*y,aspect='auto',vmin=0,vmax=100,cmap='viridis',origin='lower')
            ax.set(xticks=range(12),xticklabels=range(4,16),yticks=range(6),
                   yticklabels=[r['lo']+'–'+r['hi']+'  ('+r['count']+')' for r in v],xlabel='Accepted through draft j',title=name)
        fig.colorbar(f,ax=p,label='Survival (%)',shrink=.82)
        figure(out,3,'confidence',fig,rows)
        rows=fetch(data/'oracle-by-prefix.csv')
        fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            v=group(rows,g);prob=vec(v,'p123')
            for lo,hi,c,txt in [(0,.5,gray,'<0.50'),(.5,.9,blue,'0.50–0.90'),(.9,1.001,orange,'≥0.90')]:
                x=vec(v,'oracle_k')[(prob>=lo)&(prob<hi)].astype(int)
                if len(x):ax.plot(range(1,16),np.bincount(x,minlength=16)[1:]/len(x)*100,'.-',color=c,label=txt)
            ax.set(xticks=range(1,16,2),ylabel='Prefixes (%)',xlabel='Oracle depth',title=name)
            ax.legend(frameon=False)
        figure(out,4,'depth-by-confidence',fig,rows)
    if (d/'v1/continuation_points.csv.gz').exists():
        rows=fetch(d/'v1/continuation_points.csv.gz')
        fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            v=group(rows,g);x=vec(v,'pred');y=vec(v,'actual')
            line=[min(x.min(),y.min()),max(x.max(),y.max())]
            ax.scatter(x,y,s=.9,c=blue,alpha=.07,linewidths=0,rasterized=True)
            ax.plot(line,line,'--',color=gray,label='Ideal')
            bins=np.linspace(*line,24)
            z=[(x[q].mean(),y[q].mean()) for a,b in zip(bins,bins[1:]) if (q:=((x>=a)&(x<b))).sum()>=24]
            if z:ax.plot(*zip(*z),'.-',color=orange,label='Bin mean')
            ax.set(xlabel='Predicted continuation value',ylabel='Realized value (tokens)',title=name)
            ax.legend(frameon=False)
        figure(out,5,'continuation-calibration',fig,rows)
    s=d/'sensitivity'/'historical'
    if (s/'voi-bins.csv').exists():
        rows=[r for r in fetch(s/'voi-bins.csv') if r['feature']=='confidence' and r['subset']=='all' and r['b']=='1']
        fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            v=group(rows,g)
            for key,col,txt in [('pred_net',blue,'Predicted'),('actual_net',orange,'Realized'),('actual_gross',sage,'Realized, free first extra check')]:
                def point(m):
                    a=[r for r in v if int(r['m'])==m]
                    return np.average(vec(a,key),weights=vec(a,'prefix_seed_count'))
                ax.plot(range(1,6),[point(m) for m in range(1,6)],'.-',c=col,label=txt)
            ax.axhline(0,lw=.5,c='black')
            ax.set(xticks=range(1,6),xlabel='Observed drafts m',ylabel='Value of another check (tokens)',title=name)
            ax.legend(frameon=False)
        figure(out,6,'one-more-check',fig,rows)
    if (s/'9-simulated-price.csv').exists():
        rows=fetch(s/'9-simulated-price.csv');fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            for method,col in [('Utility-v1',orange),('Uncertainty',blue),('SVIP',sage),('Interval',gray)]:
                v=group(rows,g,method=method)
                ax.plot(range(9),vec(v,'checks'),'.-',label=method,color=col)
            ax.set(xticks=range(9),xticklabels=['0','.025','.05','.1','.2','.5','1','2','4'],title=name,
                   ylabel='Checks per round',xlabel='Simulated observation cost (ms)')
            ax.legend(frameon=False,ncol=2)
        figure(out,7,'price-sensitivity',fig,rows)
    v=d/'online/k15'
    if (v/'new-summary.csv').exists():
        rows=fetch(v/'new-summary.csv');fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            choices=['fixed5','svip-opt','dloop','dloop-full','single','interval','uncertain','utility','v2']
            vs=[group(rows,g,method=t)[0] for t in choices]
            x=vec(vs,'tok_s')
            ax.barh(range(len(x)),x,color=[blue]*(len(x)-2)+[gray,orange])
            ax.set(yticks=range(len(x)),yticklabels=choices,xlabel='Online decode (token/s)',title=name)
        figure(out,8,'new-online-comparison',fig,rows)
    src=v/'new-summary.csv' if (v/'new-summary.csv').exists() else d/'prior'/('partial-summary.csv' if draft else 'table1-summary.csv')
    if src.exists():
        rows=[r for r in fetch(src) if r['panel'] in ('fresh','primary')];fig,p=twin()
        for ax,g,name in zip(p,bands,labels):
            v0=group(rows,g);y=vec(v0,'tok_s')
            for j,r in enumerate(v0):
                col=orange if r['method'] in ('utility','v2') else blue
                ax.plot([float(r['lo']),float(r['hi'])],[j,j],c=col)
                ax.plot(y[j],j,'o',ms=3,c=col)
            ax.set(yticks=range(len(y)),yticklabels=[r['method'] for r in v0],xlabel='Online decode (token/s), 95% CI',title=name)
        figure(out,9,'throughput-CI',fig,rows)
    if (v/'traces-r0.csv').exists():
        tracks=fetch(v/'traces-r0.csv')
        fig,p=twin();rows=[]
        for ax,g,name in zip(p,bands,labels):
            ts=group(tracks,g,method='v2')
            avg=defaultdict(list)
            for r in ts:avg[r['key']].append(float(r['commit']))
            keys=sorted(avg,key=lambda k:np.mean(avg[k]))
            for idx,l,c in [(.25,'Lower quartile',blue),(.75,'Upper quartile',orange)]:
                k=keys[int(idx*len(keys))]
                vals=[r for r in ts if r['key']==k][:60];rows.extend(vals)
                ax.step(vec(vals,'round'),vec(vals,'depth'),where='post',label=l,color=c,alpha=.85)
            ax.set(xlabel='Round',ylabel='Actual draft depth',title=name)
            ax.legend(frameon=False)
        figure(out,10,'trajectories',fig,rows)
if __name__=='__main__':make(Path(sys.argv[1]),'--partial' in sys.argv)
