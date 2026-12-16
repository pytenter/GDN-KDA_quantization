"""Ten article figures from replay CSV only. Vector text stays selectable."""
from common import *
from learn import DS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from functools import lru_cache
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aa6b2','axes.linewidth':.7,'axes.axisbelow':True,'axes.labelcolor':'#243448','xtick.color':'#33455a','ytick.color':'#33455a','xtick.major.size':2,'ytick.major.size':2,'pdf.fonttype':42,'legend.frameon':False,'lines.linewidth':1.65,'legend.fontsize':8,'axes.formatter.useoffset':False})
folder=O/'figures';folder.mkdir(exist_ok=True)
colors=['#225687','#cd5516','#088270','#7A5195','#ac3856','#727e8e','#538717','#997312']
C=colors
@lru_cache(None)
def data(tab):return lines(O/(tab+'.csv'))
def rows(tab,g,**kw):
 return [r for r in data(tab) if r['group']==g and all(r[k]==str(v) for k,v in kw.items())]
def vals(r,col):return np.array([float(x[col]) for x in r])
def results(g,keys,col):
 t={x['method']:x for x in rows('all',g,panel='V3',clock='rotate',scope='both')}
 return vals([t[k] for k in keys],col)
def layout(n=1,h=3.32,w=8.4,sy=True):
 global fig,axes
 fig,axes=plt.subplots(n,2,figsize=(w,h),squeeze=False,sharey='row' if sy else False,layout='constrained')
 for col,title in zip(axes.T,('8K','32K')):
  col[0].set_title(title,pad=7)
  for ax in col:ax.grid(axis='y',color='#dfe5ec',lw=.55)
 return zip(glist,axes.T)
def save(n,csv):
 fig.savefig(folder/f'figure{n}.pdf',metadata={'CreationDate':None,'ModDate':None})
 fig.savefig(folder/f'figure{n}.png',dpi=320)
 plt.close(fig)
 chart_inputs[str(n)]={t:sha(O/(t+'.csv')) for t in csv.split()}
def ln(ax,x,y,n,k,sty='o-'):
 ax.plot(x,y,sty,label=n,color=C[k],ms=4)
chart_inputs={}
for g,(ax,) in layout():
 names=['O'+str(j) for j in range(8)]
 for j,(p,label) in enumerate([('raw','Clock only'),('ledger','V3 bill'),('charged','Fully charged')]):
  z=rows('table1_rotate',g,scope='both',pricing=p);assert [v['method'] for v in z]==names
  ln(ax,names,vals(z,'tps'),label,j,['s--','^:','o-'][j])
 ax.set_xlabel('Permitted action set')
 ax.legend(loc='upper left')
axes[0,0].set_ylabel('Oracle throughput (tok/s)')
save(1,'table1_rotate')
for g,(ax,ax1) in layout(2,4.6):
 for st in [1,2]:
  z=rows('loss_distribution',g,stage=st)
  x=np.array([1,2,3,4,5,6,7,8])
  for a,metric in [(ax,'rows'),(ax1,'lost')]:
   v=vals(z,metric);a.bar(x+(st-1.5)*.37,np.r_[v[1:8],sum(v[8:])],width=.36,color=C[st-1],label=['S1 at stop','S2 at expiry'][st-1])
   a.set_xticks(x,list('1234567')+['8+'])
 ax.legend(loc='upper right');ax1.set_xlabel('Missed acceptable drafts per early stop')
axes[0,0].set_ylabel('Early stops');axes[1,0].set_ylabel('Total drafts missed')
save(2,'loss_distribution')
for g,col in layout(2,5.6):
 for st,ax in enumerate(col,1):
  ax.plot([0,1],[0,1],'--',lw=.9,color='#828e9b')
  for j,d in enumerate(DS.tolist()+[8]):
   z=[x for x in rows('table2A',g,panel='V3',stage=st,d=d) if int(x['bin'])>=0 and x['obs']]
   a=vals(z,'pred');b=vals(z,'obs');stable=vals(z,'unstable')==0
   ax.plot(a,b,color=C[j],lw=1.1,label=f'+{d}')
   ax.scatter(a,b,s=19,facecolors='white',edgecolors=C[j]);ax.scatter(a[stable],b[stable],color=C[j],s=13)
  ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03))
  if g=='speed8':ax.set_ylabel(f'S{st}   Observed survival')
  ax.legend(ncol=2,loc='upper left',columnspacing=.8,handlelength=1)
 col[1].set_xlabel('Predicted survival')
save(3,'table2A')
for g,col in layout(3,5.45):
 for j,(ax,key,label) in enumerate(zip(col,['tps','after_error','early_pct'],['Throughput (tok/s)','Drafts past error','Early stops (%)'])):
  ln(ax,pr['rhos'],results(g,['rho'+str(p) for p in pr['rhos']],key),'',j)
  ax.set_xticks(pr['rhos']);ax.yaxis.set_major_locator(MaxNLocator(4))
  if g=='speed8':ax.set_ylabel(label)
 col[-1].set_xlabel('Price of one second (tokens)')
save(4,'all')
for g,col in layout(3,7.1):
 for ax,d in zip(col,DS):
  ax.axhline(0,c='#adb4bc',lw=.75);ax.axvline(0,c='#adb4bc',lw=.75)
  for j,key in enumerate(['M0','M1','M5']):
   z=rows('score_bins',g,method=key,d=d);ln(ax,vals(z,'pred'),vals(z,'true'),key,j,['o-','s--','^:'][j])
  a,b=ax.get_xlim();ax.plot([a,b],[a,b],ls='--',color='#888888',lw=.75);ax.set_xlim(a,b)
  if g=='speed8':ax.set_ylabel(f'+{d}   Realized gain')
 col[0].legend(loc='upper left',ncol=3,columnspacing=.85,handlelength=1)
 col[-1].set_xlabel('Predicted gain (token equivalents)')
save(5,'score_bins')
methods=['M0','M1','M2','M3','M4','M5','M6','M7']
for g,(ax,ay) in layout(2,4.55):
 ax.bar(methods,results(g,methods,'net_tokens'),color=C[2])
 ay.bar(methods,results(g,methods,'wrong_ms'),color=C[1])
axes[0,0].set_ylabel('Extra tokens committed');axes[1,0].set_ylabel('Wasted time (ms)')
save(6,'all')
for g,(ax,) in layout(h=3.9,sy=False):
 names=['V3']+methods
 for j,key in enumerate(names):
  ax.scatter(results(g,[key],'after_error'),results(g,[key],'keep8'),color=C[j%8],label=key,marker=['o','D','^','s','X','P','v','*','d'][j],s=44,edgecolor='white',linewidths=.45)
 ax.set_xlabel('Extra drafts past the first error per stop')
 ax.set_ylabel('Reach 8 given L ≥ 8 (%)')
 ax.legend(bbox_to_anchor=(.5,1.015),loc='lower center',ncol=5,columnspacing=.68,handletextpad=.1)
 ax.set_title('8K' if g=='speed8' else '32K',pad=40)
save(7,'all')
for g,(ax,) in layout(h=3.67):
 for j,(key,mode,label) in enumerate([('M1','frozen','M1'),('M5','frozen','M5'),('M3','frozen','M3'),('M5','reselect','M5 stage gate')]):
  z=rows('cost_scan',g,clock='rotate',panel='V3',method=key,mode=mode)
  ln(ax,vals(z,'us'),vals(z,'tps'),label,j,['o-','s-','^-','d--'][j])
 ax.axhline(results(g,['V3'],'tps')[0],ls=':',color='#303e4d',label='V3',lw=1.1)
 ax.set_xlabel('Incremental decision cost (µs / call)')
 ax.legend(ncol=2,loc='lower left',columnspacing=.85,handlelength=1.4)
axes[0,0].set_ylabel('Charged throughput (tok/s)')
save(8,'cost_scan all')
for g,(ax,) in layout(h=3.22):
 names=['V3','M1','M5','O5','Oracle']
 value=results(g,names,'tps')
 ax.barh(names,value[-1]-value,color=[C[5],C[0],C[1],C[2],C[3]])
 ax.invert_yaxis() if not ax.yaxis_inverted() else None
 ax.set_xlim(0,36);ax.grid(False);ax.grid(axis='x',color='#dfe5ec',lw=.55)
 for j,dif in enumerate(value[-1]-value):ax.text(dif+.4,j,f'{dif:.3f}',va='center',fontsize=8)
 ax.set_xlabel('Gap to unrestricted oracle (tok/s)')
save(9,'all')
for g,(ax,) in layout(h=3.3):
 ax.axvline(0,c='#536477',ls='--',lw=1)
 for j,key in enumerate(['static','noearly','V3','M1']):
  r=rows('paired',g,reference=key,primary=1)[0]
  l,t0,h=map(float,[r['lo'],r['gain'],r['hi']])
  ax.errorbar([t0],[j],xerr=[[t0-l],[h-t0]],color=C[j],fmt='o',capsize=4,lw=1.7)
 ax.set(yticks=range(4),yticklabels=['Static','No early lock','V3','Calibrated M1'],ylim=(-.55,3.55),xlim=(-1.85,1.45),xlabel='M5 throughput change (%)')
 ax.tick_params(labelleft=True)
save(10,'paired')
dump(O/'plot_inputs.json',chart_inputs)
