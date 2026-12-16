"""Plots consume only CSV. All seven use the strict V3 set, with no V4 pooling."""
from base import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import MaxNLocator
P=O/'figures'
navy='#173653';blue='#3967ac';teal='#087d75';amber='#c46125';gold='#bc8715';gray='#73869c';purple='#7551a0';red='#b23c58'
palette=[navy,gray,purple,teal,gold,amber,red,blue]
labels=['V3','Forced b=1','No early lock','Interrupt','Extend once','Repeat extension','Both','Alarm']
markers=['o','X','P','D','v','s','^','h']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':navy,'axes.titlecolor':navy,'xtick.color':navy,'ytick.color':navy,'text.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b4c2d1','pdf.fonttype':42,'axes.axisbelow':True,'legend.frameon':False})
def using(name):
    out={g:[] for g in G}
    for r in rows(O/name):
        if r['panel']=='V3':out[r['group']].append(r)
    return out
write(O/'plot_prefixes.csv',({k:r[k] for k in ['panel','group','L','k','lock','regret']} for r in rows(Z/'prefixes.csv') if r['panel']=='V3'))
a=using('table1.csv');b=using('table4.csv');c=using('cost_curve.csv');d=using('plot_prefixes.csv')
def plots(title,sub,legend=False,share=True,facets=True):
    fig,ax=plt.subplots(1,2,figsize=(11,5.3 if legend else 4.9),sharey=share)
    fig.subplots_adjust(left=.085,bottom=.285 if legend else .153,top=.74,right=.977,wspace=.22 if not share else .10)
    fig.text(.042,.925,title,size=16,weight='bold')
    fig.text(.042,.862,sub,size=10,color='#445970')
    for i,(g,p) in enumerate(zip(G,ax)):
        p.set_title(f"{'a' if not i else 'b'}   /   {qid(g)} input     ·     {len(d[g]):,} prefixes",loc='left',pad=9,size=11,weight='bold')
        p.grid(axis='y',color='#e8edf2',lw=.8)
    return fig,ax
def lg(fig):
    fig.legend(handles=[Line2D([],[],marker=mk,color=col,label=f'B{i}  {name}',lw=0,markersize=7) for i,(name,col,mk) in enumerate(zip(labels,palette,markers))],ncol=4,loc='lower center',bbox_to_anchor=(.52,.02),columnspacing=2)
def export(fig,num):
    for ext in ['png','pdf']:fig.savefig(P/f'figure{num}.{ext}',dpi=320,facecolor='white',metadata={'Creator':'GDN adaptive MTP offline analysis'})
    plt.close(fig)
def v(data,k):return np.array([float(r[k]) for r in data])
fig,ax=plots('How much of the oracle gap can one change close?', 'Fraction of the throughput gap recovered, relative to V3. Each row is a separate intervention.')
fig.subplots_adjust(left=.25)
names=['A1','A6','A7','A2','A4-8','A3','A8','A2+A3','A9']
yt=['Remove decision cost','Detect at existing checks','Check each draft, priced','Cut after first error','Extend only if L ≥ 8','Fix all early stops','Stop at first error, free','Cut + extend','Full oracle']
for p,g in zip(ax,G):
    data={r['method']:float(r['closed_pct']) for r in a[g]}
    x=[data[k] for k in names]
    p.grid(False);p.grid(axis='x',color='#e8edf2')
    p.barh(np.arange(len(x)),x,height=.62,color=[gray,blue,blue,blue,amber,amber,teal,teal,navy])
    for i,q in enumerate(x):p.text(q+1.4,i,f'{q:.1f}',va='center',fontsize=9)
    p.set(xlim=(0,116),ylim=(len(x)-.4,-.65),xlabel='Oracle gap closed (%)',yticks=range(len(x)),yticklabels=yt,xticks=[0,25,50,75,100])
export(fig,1)
for num,column,subject in [(2,'k','Final draft depth'),(3,'lock','First lock position')]:
    fig,ax=plots(subject+' versus realized acceptance','Cell counts use a common square-root color scale. L = 15 is right-censored. The dashed line marks equality.')
    fig.subplots_adjust(right=.89,left=.08)
    matrices=[]
    for g in G:
        arr=np.zeros((15 if num==2 else 14,16),int)
        np.add.at(arr,(v(d[g],column).astype(int)-1,v(d[g],'L').astype(int)),1)
        matrices.append(arr)
    cm=colors.LinearSegmentedColormap.from_list('gdn',['#f4f7fa','#a9d8d6','#319693','#154468','#0e203b'])
    norm=colors.PowerNorm(.5,vmin=0,vmax=max(z.max() for z in matrices))
    for p,z in zip(ax,matrices):
        p.grid(False);size=len(z)
        im=p.imshow(z,origin='lower',extent=(-.5,15.5,.5,size+.5),aspect='auto',cmap=cm,norm=norm,interpolation='nearest')
        p.plot([.5,size+.5],[.5,size+.5],color=amber,lw=1.3,ls='--')
        p.set(xlabel='Accepted length L',xticks=[0,2,4,6,8,10,12,14,15],yticks=list(range(1,size+1,2)))
        for j,i in zip(*np.where(z>=16)):
            p.text(i,j+1,str(z[j,i]),color='white' if norm(z[j,i])>.52 else navy,bbox=dict(facecolor=cm(norm(z[j,i])),edgecolor='none',pad=.2) if i==j+1 else None,fontsize=7,ha='center',va='center')
    ax[0].set_ylabel(subject+(' k' if num==2 else ' m'))
    fig.colorbar(im,cax=fig.add_axes([.912,.155,.014,.58]),label='Prefixes')
    export(fig,num)
fig,ax=plots('Where is net utility lost?', 'Each bar is a share of total loss at the training-fold token price. Exact-depth rounds can still incur decision costs.')
fig.subplots_adjust(bottom=.235)
for p,g in zip(ax,G):
    l=v(d[g],'L');k=v(d[g],'k');w=v(d[g],'regret');bottom=np.zeros(7);bounds=[0,2,4,7,11,14,15]
    for part,name,col in [(k>l,'Excess drafts',blue),(k<l,'Early stop',amber),(k==l,'Exact length',gray)]:
        y=np.bincount(np.searchsorted(bounds,l),weights=w*part,minlength=7)*100/w.sum()
        p.bar(range(7),y,bottom=bottom,width=.7,label=name,color=col)
        bottom+=y
    for i,q in enumerate(bottom):p.text(i,q+.4,f'{q:.1f}',ha='center',fontsize=9)
    p.set(xticks=range(7),xticklabels=['0','1–2','3–4','5–7','8–11','12–14','15+'],xlabel='Accepted length L',ylim=(0,25))
ax[0].set_ylabel('Share of net utility loss (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=3)
export(fig,4)
def dots(p,x,y,offset):
    for i,(xx,yy) in enumerate(zip(x,y)):
        p.scatter(xx,yy,s=71,marker=markers[i],color=palette[i],edgecolors='white',lw=.7,zorder=5)
        dx,dy=offset.get(i,(8,4))
        p.annotate('B'+str(i),(xx,yy),xytext=(dx,dy),textcoords='offset points',color=palette[i],weight='bold',fontsize=9,arrowprops=dict(arrowstyle='-',color=palette[i],lw=.65,shrinkA=0,shrinkB=5) if max(abs(dx),abs(dy))>15 else None)
fig,ax=plots('Do more decisions buy higher throughput?', 'Each point uses all prompts and the measured cost model. Dashed lines mark the V3 reference.',True)
for j,(p,g) in enumerate(zip(ax,G)):
    x=v(b[g],'checks');y=v(b[g],'tok_s')
    p.axhline(y[0],color=gray,ls='--',lw=1)
    dots(p,x,y,({4:(7,-12),6:(6,4)} if not j else {0:(-29,-11),7:(-30,11),3:(7,9),4:(-18,-10),6:(6,-12),1:(8,4),2:(6,7)}))
    p.set(xlim=(2.45,6.5),ylim=(140.85,143.34),xlabel='Predictor checks per round')
ax[0].set_ylabel('Replay throughput (tokens/s)');lg(fig);export(fig,5)
fig,ax=plots('Throughput under different decision costs','Actions stay fixed. The price replaces the measured predictor fee. Segment and monitor costs remain in the ledger.',True)
for p,g in zip(ax,G):
    for j,col in enumerate(palette):
        sub=[r for r in c[g] if r['method']==f'B{j}']
        p.plot(v(sub,'us'),v(sub,'tok_s'),marker=markers[j],ms=4,color=col,lw=1.55,linestyle='--' if j in [0,1,5] else '-')
    p.set(xlabel='Cost per predictor check (µs)',xticks=[0,200,400,600,800,1000])
ax[0].set_ylabel('Replay throughput (tokens/s)');lg(fig);export(fig,6)
fig,ax=plots('Long-chain retention and wasted drafts','Retention is P(k ≥ 8 | L ≥ 8). Wasted drafts include the first rejected token. Upper left is preferable.',True)
for j,(p,g) in enumerate(zip(ax,G)):
    x=v(b[g],'waste');y=v(b[g],'keep8')
    p.set(xlim=(1.27,2.02),ylim=(61.5,74),xlabel='Wasted drafts per round')
    dots(p,x,y,({0:(8,0),7:(-13,10),4:(-12,-15)} if not j else {0:(8,18),7:(-25,19),3:(-35,5),1:(-24,-13),4:(-11,-26),5:(29,16),6:(25,-18),2:(-12,-15)}))
ax[0].set_ylabel('Long-chain retention (%)');lg(fig);export(fig,7)
print('Rendered 7 paired figures from CSV.')


# A contact sheet for browsing. Every number comes from the same plotted CSVs.
overview,axes=plt.subplots(4,2,figsize=(22,21.2),facecolor='#e6edf2')
overview.subplots_adjust(top=.996,bottom=.004,left=.004,right=.996,hspace=.017,wspace=.009)
for i,p in enumerate(axes.flat):
    p.axis('off')
    if i<7:
        p.imshow(plt.imread(P/f'figure{i+1}.png'),extent=(0,1,0,1),aspect='auto')
        p.set(xlim=(0,1),ylim=(0,1))
    else:
        p.add_patch(Rectangle((0,0),1,1,fc=navy,transform=p.transAxes))
        p.text(.06,.85,'Utility-v3   /   Paired prefix replay',color='white',weight='bold',fontsize=22)
        p.text(.06,.75,'Qwen3.5-9B     ·     2,852 strict prefixes     ·     128 prompts',color='#b5d5eb',fontsize=15)
        for j,g in enumerate(G):
            x=.06+j*.48
            tab={r['method']:float(r['closed_pct']) for r in a[g]}
            bt={r['method']:float(r['vs_v3']) for r in b[g]}
            p.text(x,.60,qid(g)+' input',color='#b5d5eb',fontsize=16)
            for k,(val,lbl) in enumerate([(tab['A3'],'gap closed by fixing early stops'),(tab['A2'],'gap closed by cutting after error'),(bt['B3'],'gain from rescoring during fill')]):
                p.text(x,.49-.16*k,f'{val:.3f}%',color='white',weight='bold',fontsize=18)
                p.text(x,.44-.16*k,lbl,color='#b5d5eb',fontsize=13)
overview.savefig(P/'overview.png',dpi=115);plt.close(overview)
