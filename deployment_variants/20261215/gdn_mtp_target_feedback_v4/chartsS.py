"""Rebuild the plotted series from receipts. Preserve each plotted CSV next to the PNG."""
from pathlib import Path
import sys,numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from prepare import read
ink='#122842';teal='#05756A';gold='#B65619';blue='#3A63A1';grey='#728394';purple='#725694'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a4b5c3','axes.titleweight':'bold','text.color':ink})
titles=['Draft confidence and actual target match','Does disagreement predict a shorter accepted prefix?','How long does the previous signal last?','What remains after removing local feedback?','Detecting errors among highly confident proposals','Stopping early and retaining long opportunities','How often is each depth selected?','Predicted versus observed acceptance length','Where does the lost utility come from?','Independent online throughput vs. V3']
def charts(title='selection',final=True):
    td=Path('report')/title;dest=td/'figures';dest.mkdir(exist_ok=True,parents=True)
    def data(f):return pd.read_csv(td/(f+'.csv'))
    def mechanism(f):return pd.read_csv(Path('analysis')/(title+'-'+f+'.csv'))
    def fig(n,df,xlab,ylab,plot,foot):
        f,axes=plt.subplots(1,2,figsize=(11.2,5))
        f.subplots_adjust(left=.09,right=.965,bottom=.23,top=.82,wspace=.29)
        for a,g,t in zip(axes,['speed8','speed32'],['8K input','32K input']):
            a.set_title(t,loc='left',pad=10);a.set_xlabel(xlab);a.set_ylabel(ylab)
            a.grid(axis='y',color='#d8e3eb',linewidth=.6);a.set_axisbelow(True)
            plot(a,df[df.group==g])
        handles,labels=axes[0].get_legend_handles_labels()
        if labels:f.legend(handles,labels,ncol=min(5,len(labels)),loc='lower center',bbox_to_anchor=(.5,.06),fontsize=9)
        f.text(.09,.95,titles[n-1],size=16,weight='bold');f.text(.97,.95,f'{n:02d}  /  10',ha='right',color=grey)
        f.text(.09,.028,foot,fontsize=9,color='#405770')
        df.to_csv(dest/f'figure-{n:02d}.csv',index=False)
        f.savefig(dest/f'figure-{n:02d}.png',dpi=185,facecolor='white');plt.close(f)
    df=mechanism('M4');df=df.loc[df.predictor=='smoothed'].copy()
    def first(a,p):
        a.plot([0,1],[0,1],'--',lw=1.1,color=grey,label='Identity')
        a.plot(p.confidence,p.hit,'o-',color=teal,label='Observed')
        a.plot(p.confidence,p.p_hat,'s:',ms=4,color=gold,label='Calibrated')
    fig(1,df,'Draft top-1 probability','Target match rate',first,'Only positions reached before or at the first rejection. Calibration uses training-fold counts, with shrinkage by depth.')
    df=mechanism('M2');df=df[(df.scope=='first')&(df.n>0)]
    def two(a,p):
        for band,color in zip(['low','middle','high'],[teal,blue,gold]):
            q=p[p.history==band]
            a.plot([list([0.,.5,.7,.9,.95,.99]).index(round(x,2)) for x in q.low],q.capped_L,'o-',color=color,label=band.title())
        a.set_ylim(bottom=0);a.set_xticks(range(6),["0.00","0.50","0.70","0.90","0.95","0.99"])
    fig(2,df,'Current confidence bin, lower edge','Mean accepted length (cap 15)',two,'First decision of sampled rounds. Lines group prior four-round absolute log disagreement by training-fold tertiles.')
    df=mechanism('M3');df=df[(df.task=='all')&(df.window.astype(str)=='4')]
    def three(a,p):
        a.axhline(0,ls='--',color=grey,lw=1)
        a.plot(p.lag,p.raw,'o-',color=gold,label='Raw');a.plot(p.lag,p.adjusted,'o-',color=teal,label='Controlled')
        a.fill_between(p.lag.to_numpy(),p.lo.to_numpy(),p.hi.to_numpy(),color=teal,alpha=.12)
    fig(3,df,'Prediction horizon (rounds)','Correlation with first rejection',three,'Earlier absolute log disagreement over four rounds. Shading shows 95% prompt-cluster intervals after controls.')
    df=data('T2');names=['A','B','F','permuted','swap','matched','H','shuffle','cross','constant','width'];df=df[df.model.isin(names)]
    def four(a,p):
        q=p.set_index('model').reindex(names)
        a.bar(np.arange(len(q)),q.brier,color=[grey,blue,teal,gold,gold,grey,teal,gold,gold,gold,grey])
        a.set_xticks(range(len(q)),['Draft','Length','F','F-in','F-out','F-size','H','H-in','H-out','Mean','H-size'],fontsize=8,rotation=39)
    fig(4,df,'Information available','Mean survival Brier score',four,'Lower is better. F residual, H full. In/out swap within/across prompts. Size matches parameters with draft-only inputs.')
    df=data('err_pr');df=df[df.method.isin(['A','B','compactD','F','H'])]
    def five(a,p):
        for name,c in zip(['A','B','compactD','F','H'],[grey,blue,teal,gold,purple]):
            z=p[p.method==name];a.plot(z.recall,z.precision,lw=1.4,color=c,label=name)
        a.set_xlim(0,1)
        a.set_yscale('symlog',linthresh=.004)
        a.set_ylim(0,1.06)
        a.set_yticks([0,.002,.005,.01,.025,.05,.1,.25,.5,1.],['0','.002','.005','.01','.025','.05','.1','.25','.5','1'])
        q=data('T6')
        ref=q[(q.group==p.group.iloc[0])&(q.method=='B')&(q.conf==.95)].iloc[0]
        a.axhline(ref.rate,ls=':',lw=1,color=ink)
    fig(5,df,'Error recall','Error precision',five,'Confidence >= 0.95. Dotted line shows prevalence. Precision uses a log scale above 0.004. Only first errors count.')
    df=data('M5');df=df[df.model.isin(['A','B','H','compactD','F'])]
    def six(a,p):
        for name,c in zip(['A','B','H','compactD','F'],[grey,blue,teal,gold,purple]):
            z=p[p.model==name].sort_values('edge');a.plot(z.false_stop,z.keep8,'o-',color=c,label=name)
        a.set_xlim(left=0);a.set_ylim(0,1.05)
    fig(6,df,'Fraction stopped before L','P(depth >= 8 | L >= 8)',six,'Out-of-fold threshold sweep. Only fully timed nested prefixes are used. The corresponding throughput is in the CSV.')
    df=data('depth');df=df[df.method.isin(['Oracle','A','B','compactD','V3'])]
    def seven(a,p):
        for name,c in zip(['Oracle','A','B','compactD','V3'],[ink,grey,blue,teal,gold]):
            z=p[p.method==name];a.plot(z.k,z.share,'o-',ms=3,color=c,label=name)
        a.set_xticks([1,3,5,7,9,11,13,15])
    fig(7,df,'Selected depth','Share of paired prefixes',seven,'Offline replay only. Oracle uses complete, measured all-depth costs and can see the outcome.')
    parent=read(Path('fit')/title/'matched-parent.json') if (Path('fit')/title/'matched-parent.json').exists() else 'H'
    if Path('fit/freeze.json').is_file():parent=read(Path('fit/freeze.json'))['best_feature']
    df=data('prediction');df=df[df.method==parent]
    def eight(a,p):
        a.grid(False)
        z=np.histogram2d(p.label,p.pred_L,[np.arange(-.5,16,.999999),np.arange(-.5,16,.999999)])[0]
        im=a.imshow(z,origin='lower',extent=[-.5,15.5,-.5,15.5],aspect='auto',cmap='GnBu')
        a.figure.colorbar(im,ax=a,fraction=.04,pad=.03);a.plot([0,15],[0,15],ls='--',lw=.8,color=grey)
    fig(8,df,'Predicted mean L','Observed L (cap 15)',eight,'Out-of-fold estimates after the first proposal. Color is the number of prefixes. Selected feedback family: '+parent+'.')
    names=['A','B',parent,parent+'-multi-regret'];df=data('T7');df=df[df.model.isin(names)]
    def nine(a,p):
        p=p.set_index('model').reindex(names)
        a.bar(range(4),p.miss_regret,color=gold,label='Too early')
        a.bar(range(4),p.waste_regret,bottom=p.miss_regret,color=teal,label='Too late')
        a.bar(range(4),np.maximum(0,p.regret-p.miss_regret-p.waste_regret),bottom=p.miss_regret+p.waste_regret,color=grey,label='Remainder')
        a.set_xticks(range(4),['Draft','Length','Feedback','+ Regret'])
    fig(9,df,'Policy','Lost utility per prefix (tokens)',nine,'Measured all-depth times, plus measured controller cost model. Each prefix uses its fold-specific throughput price.')
    if not final:return
    df=pd.read_csv('report/test/paired.csv')
    df=df[(df['base']=='v3')&(df.subset=='all')]
    def ten(a,p):
        p=p.sort_values('method');q=np.arange(len(p))
        a.axvline(0,linestyle='--',color=grey,lw=1)
        a.hlines(q,p.lo,p.hi,color=teal,linewidth=2)
        a.plot(p.delta_pct,q,'o',color=ink)
        a.set_yticks(q,[str(x).removeprefix('v4').title() for x in p.method]);a.set_ylim(-.6,3.6)
    fig(10,df,'Change vs V3 (%)','',ten,'Natural EOS. Ratio of aggregate decode rates. Error bars are 95% intervals from 10,000 prompt-cluster resamples.')
if __name__=='__main__':charts(sys.argv[1],len(sys.argv)<3)
