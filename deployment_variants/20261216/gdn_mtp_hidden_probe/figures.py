from common import *
import matplotlib as m
m.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
m.rcParams.update({'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#afbdc6','axes.labelcolor':'#243748','xtick.color':'#35465e','ytick.color':'#35465e','axes.titleweight':600,'axes.titlesize':11,'font.size':9,'legend.frameon':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
navy='#254c70';teal='#007c76';orange='#bc5427';grey='#8797a7';purple='#7858a5'
colors=dict(H0=grey,H2=navy,H3='#0088b4',H4=orange,H5=teal,H8=purple,H9=grey,R7=teal,R8=orange,R9=purple)
caps=[]
def get(name,g,**kw):
 return [r for r in lines(O/(name+'.csv')) if r['group']==g and all(r[x]==str(k) for x,k in kw.items())]
def row(name,g,**kw):
 r=get(name,g,**kw);assert len(r)==1,(name,kw,len(r));return r[0]
def col(r,s):return np.array([float(x[s]) if x[s] else np.nan for x in r])
def finish(no,y,cap,draw,legend=False):
 fig,axs=plt.subplots(1,2,figsize=(8.25,3.2),layout='constrained')
 for ax,g in zip(axs,glist):
  ax.set_axisbelow(True);ax.grid(axis='y',color='#dfe7ec',lw=.65)
  ax.set_title(g.removeprefix('speed')+'K inputs',loc='left',color='#243748')
  ax.set_ylabel(y);draw(ax,g)
  if no==3:ax.legend(loc='upper left',ncol=3,fontsize=7.5,columnspacing=.8,handlelength=1.1)
  elif legend:ax.legend(fontsize=7.5,ncol=2,loc='best',handlelength=1.5,columnspacing=1.2)
 p=O/'figures'/('fig%02d'%no)
 for ext in ('png','pdf'):fig.savefig(p.with_suffix('.'+ext),dpi=320,bbox_inches='tight',metadata={'Creator':'GDN MTP Hidden State Probe'})
 plt.close(fig);caps.append(dict(figure=no,caption=cap))
def f1(a,g):
 r=row('table1',g,rep='rotate',policy='A');y=[float(r[k]) for k in ['missed','wasted','length_loss','fees']]
 a.bar(['Missed','False add','Length','Fees'],y,color=[teal,orange,navy,grey],width=.68)
 for j,v in enumerate(y):a.text(j,v+max(y)*.035,f'{v:.3f}',ha='center')
 a.set_ylim(0,max(y)*1.19)
finish(1,'Token equivalents','Opportunity errors, length regret and the common controller cost under a fixed price. Each value averages three held-clock rotations on the original development panel.',f1)
def f2(a,g):
 keys=['H0','H1','H2','H3','H4','H5','H6','H7','H8','H9','H10']
 y=[row('table3',g,method=k) for k in keys];j=np.arange(len(y))
 for shift,tag,c in [(-.17,'ap',teal),(.17,'auc',navy)]:a.bar(j+shift,col(y,tag),width=.32,label='AUPRC (AP)' if tag=='ap' else 'AUROC',color=c)
 a.set_xticks(j,keys,fontsize=8);a.set_ylim(0,1.06)
finish(2,'Score','Prompt-held-out opportunity prediction on the pilot. H1 adds confidence history. H2 contains confidence and V3 signals. H3 to H6 add representations and H8 to H9 are negative controls.',f2,True)
def f3(a,g):
 r=get('table4',g);x=np.arange(6)
 a.axhline(0,lw=1,color=grey)
 for k,off in [('H3',-.17),('H4',0),('H5',.17)]:
  v=col(r,k+'_diff');lo=col(r,k+'_lo');hi=col(r,k+'_hi')
  a.vlines(x+off,lo,hi,color=colors[k],lw=1.1);a.scatter(x+off,v,s=15,color=colors[k],label=k)
 a.set_xticks(x,['<.50','.50–.70','.70–.90','.90–.95','.95–.99','≥.99'],rotation=24);a.set_xlabel('Top-1 probability')
finish(3,'AP change vs H2','Within-bin AP differences and question-clustered 95% intervals. Bins without both classes or with one prompt have no interval. Rare positives make these estimates exploratory.',f3,True)
def f4(a,g):
 for k in ('H2','H3','H4','H5','H9'):
  r=get('pr',g,method=k);a.step(col(r,'recall'),col(r,'precision'),where='post',lw=1.1,color=colors[k],label=k)
 a.set_xlabel('Recall');a.set_xlim(0,1);a.set_ylim(0,1.04)
finish(4,'Precision','Precision–recall curves for the first held timing rotation. Ranking the same prefixes isolates discriminative ability from changes to the action budget.',f4,True)
def curves(a,g,err=False):
 for k in ('H2','H3','H4','H5','H9'):
  r=get('curves',g,method=k)
  a.plot(col(r,'wasted_ms')/3 if err else col(r,'pct'),col(r,'extra' if err else 'good')/3,lw=1.5,color=colors[k],label=k)
 a.set_xlabel('Unprofitable extension time (ms)' if err else 'Fraction extended (%)')
finish(5,'Recovered positive utility','Positive utility recovered by ranking eligible stops and retaining M5 lengths. The curves vary the extension fraction retrospectively.',curves,True)
finish(6,'Extra committed tokens','Cost of unprofitable extensions versus extra committed tokens. Judgement overhead is accounted for separately in the policy replay.',lambda a,g:curves(a,g,True),True)
def f7(a,g):
 a.axhline(0,lw=.9,color=grey);x=np.arange(3)
 for ix,k in enumerate(['R7','R8','R9']):
  v=[float(row('table5',g,scope=s,policy=k,cost='deployed')['vsM5']) for s in ('S1','S2','both')]
  a.bar(x+(ix-1)*.26,v,width=.24,color=colors[k],label=k)
 a.set_xticks(x,['Immediate','Locked','Both']);a.margins(y=.2)
finish(7,'Throughput change (%)','Changes relative to M5 on the same intervention scope, with measured controller costs. S1 and S2 refer to immediate and locked stops.',f7,True)
def f8(a,g):
 r=get('table3',g);d={x['method']:x for x in r}
 dd=[j for j in (8,16,32,64,128) if j==16 or 'H5_'+str(j) in d]
 ap=[float(d['H5' if j==16 else 'H5_'+str(j)]['ap']) for j in dd]
 x=np.arange(len(dd));a.plot(x,ap,'o-',color=teal,ms=6);a.set_xticks(x,[str(j)+' PCs\n'+str(2*j*4096//1024)+' Ki MAC' for j in dd]);a.margins(x=.32,y=.25)
 a.axhline(float(d['H2']['ap']),ls='--',color=grey,lw=1);a.set_xlabel('Components per source and projection work')
 a.text(.04,.97,'   /   '.join(f'{k} PCs   {float(row("cost_stats",g,depth="all",kind="component",part=q)["wall_us"]):.3f} µs' for k,q in [(16,'project'),(32,'project32')]),va='top',transform=a.transAxes,fontsize=8)
finish(8,'Average precision','PCA dimension and projection work for the two sources. Work is in thousands of multiply–accumulates (1 Ki = 1024). Latency is measured on the card with both inputs resident. Dashes indicate H2.',f8)
def f9(a,g):
 rr=get('sensitivity',g)
 for tag,c in [('strong',grey),('M5',navy)]:a.axhline(float(rr[0][tag]),label=tag,color=c,lw=.9,ls='--')
 for k in ('R7','R8','R9'):
  r=[q for q in rr if q['policy']==k]
  a.plot(col(r,'us'),col(r,'tps'),color=colors[k],label=k)
  s=row('table6',g,policy=k,scope='both');a.scatter(float(s['us_deployed']),float(s['real']),s=20,color=colors[k])
 a.set_xlabel('Extra cost per call (µs)')
finish(9,'Replay throughput (tok/s)','Controller-cost sensitivity. Each eligible call pays the fee even when no extension is made. Dots show the charged estimates, including scalar readback.',f9,True)
def f10(a,g):
 r=[v for v in get('table5',g,scope='both') if v['cost'] in ('frozen','deployed')];x={v['policy']:float(v['tps']) for v in r}
 keys=['R0','R4','R7','R8','R9','R11','R12'];xs=[x[k] for k in keys]
 a.scatter(range(len(keys)),xs,c=[navy,grey,teal,teal,teal,orange,orange],s=38)
 a.set_xticks(range(len(keys)),['V3','M5','R7','R8','R9','Restr.','Full'],rotation=18);a.margins(y=.19,x=.12)
 for j,v in enumerate(xs):a.annotate(f'{v:.3f}',(j,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
finish(10,'Replay throughput (tok/s)','V3, M5 and all preregistered hidden-state policies versus the restricted and unrestricted oracles. Upper bounds use a separate timing rotation for evaluation.',f10)
write(O/'captions.csv',caps)
