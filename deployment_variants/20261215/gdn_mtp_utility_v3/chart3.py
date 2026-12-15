from tables3 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'figure.dpi':120,'pdf.fonttype':42})
palette=['#116477','#d46a32','#508442','#83498b','#3276b4','#9d7341','#84868e','#102538']
def publish(out,num,title,frame,draw,ylab,xlab):
    if frame.empty:return
    name=f'fig{num:02}'
    frame.to_csv(out/(name+'.csv'),index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.75),layout='constrained',sharey=num not in [7,10])
    for i,(ax,g) in enumerate(zip(axes,DATASETS)):
        ax.set_prop_cycle('color',palette)
        ax.set_title('8K' if i==0 else '32K',loc='left')
        ax.grid(axis='y',color='#dadfe4',lw=.6)
        ax.set_xlabel(xlab)
        if not i:ax.set_ylabel(ylab)
        draw(ax,frame[frame.group==g])
    h,l=axes[0].get_legend_handles_labels()
    if h and num!=7:
        fig.legend(h,l,ncol=min(5,len(l)),loc='outside lower center',frameon=False,fontsize=8)
    fig.suptitle(title,fontsize=13,fontweight='bold',color='#102538')
    for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=190,bbox_inches='tight')
    plt.close(fig)
def curves(key,x,y,pct=False):
    def plot(ax,q):
        for label,z in q.groupby(key,sort=False):
            z=z.sort_values(x);ax.plot(z[x],z[y]*(100 if pct else 1),'.-',ms=6,label=str(label),lw=1.6)
    return plot
def plots(data,out):
    out.mkdir(exist_ok=True)
    d=data
    pub=lambda *x:publish(out,*x)
    pub(1,'Fixed depth on matched prefixes',d['fixed'],curves('scope','k','tok_s'),'Tokens/s','Draft depth k')
    pub(2,'Depth selection on held-out folds',d['depth-dist'],curves('method','depth','share',True),'Share of prefixes (%)','Draft depth k')
    pub(3,'First-proposal confidence and selected depth',d['confidence'].sort_values('confidence_band'),curves('method','confidence_band','k'),'Mean depth','Within-band confidence quartile')
    def calib(ax,z):
        ax.plot([0,1],[0,1],color='#bbb',ls='--')
        curves('model','forecast','observed')(ax,z);ax.set_xlim(0,1);ax.set_ylim(0,1)
    if len(d['calibration']):pub(4,'Survival forecasts after one proposal',d['calibration'].query('m==1'),calib,'Observed survival','Forecast survival')
    def gain(ax,z):
        ax.axhline(0,c='#666',lw=.7)
        curves('b','m','paired_gain')(ax,z)
    pub(5,'Net value of continuing for b proposals on held-out folds',d['voi'],gain,'Net gain (token equivalents)','Observed depth m')
    def gaps(ax,z):
        ax.bar([str(i) if i else 'Lock' for i in z.action],100*z.share,color=[palette[1]]+[palette[0]]*(len(z)-1))
    pub(6,'Lock decisions and intervals between checks',d['actions'],gaps,'Share of checks (%)','Action or additional proposals b')
    if '11_behavior' in d:
        q=d['11_behavior'].dropna(subset=['checks']).copy()
        def cloud(ax,z):
            for m,x in z.groupby('method'):
                ax.scatter(x.checks,x.tok_s,label=m,s=34,color=palette[1] if m=='v3' else palette[0],alpha=.9)
                if m in ('v3','v2','dloop-full','period','svip-opt','forced'):ax.annotate(m,(x.checks.iloc[0],x.tok_s.iloc[0]),xytext=(2,4),textcoords='offset points',fontsize=7)
            ax.margins(.15,.2)
        pub(7,'Measured online throughput and number of checks',q,cloud,'Decode tokens/s','Checks per emitting round')
    pp=d['price'];q=pp[pp.method.isin(['once3','sched0','sched2','adaptive','forced','noearly'])]
    pub(8,'Offline decision-price sensitivity with actions held fixed',q,curves('method','us','tok_s'),'Estimated tokens/s','Price per check (microseconds)')
    def stack(ax,z):
        ax.bar(z.method,z.depth_loss,label='Depth choice')
        ax.bar(z.method,z.exec_loss,bottom=z.depth_loss,label='Execution surcharge')
    pub(9,'Utility loss relative to the hindsight action',d['loss-total'],stack,'Token equivalents / prefix','Method')
    if '10_paired' in d:
        q=d['10_paired'].query("subset=='all'").copy()
        def cis(ax,z):
            z=z.sort_values('delta_pct')
            ax.axvline(0,color='#555',lw=.8,ls='--')
            ax.hlines(z.method,z.lo,z.hi,lw=1.6,color=palette[0])
            ax.scatter(z.delta_pct,z.method,marker='o',s=18,color=palette[1],zorder=3)
        pub(10,'Utility-v3 relative to each comparator, 95% paired intervals',q,cis,'Comparator','Change in decode throughput (%)')
