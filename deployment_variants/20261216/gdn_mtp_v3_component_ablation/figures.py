from assemble import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#e1e7ee','grid.linewidth':.6,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':11,'xtick.major.size':0,'ytick.major.size':0,'text.color':'#12273f','axes.labelcolor':'#12273f','legend.frameon':False,'pdf.fonttype':42})
pal=['#15659b','#d86b38','#14837b','#6d54a5','#a84062','#42526a','#8297b4']
pp=w/'figures';tt=w/'tables'
for d in [pp,tt]:d.mkdir(exist_ok=True)
table=[csvin(w/(k+'.csv')) for k in names]
def value(j,g,name,key='tok_s'):return float(next(a[key] for a in table[j-1] if a['method']==name and a['group']==g))
def save(fig,j):
 fig.tight_layout(pad=1.1,w_pad=2.2)
 for ext in ['png','pdf']:fig.savefig(pp/f'fig{j:02d}.{ext}',dpi=220,bbox_inches='tight',pad_inches=.10)
 plt.close(fig)
def panels():
 fig,axs=plt.subplots(1,2,figsize=(8.1,3.1))
 for g,ax in zip(GG,axs):ax.set_title(g[5:]+'K')
 return fig,axs
def figs():
 f,axs=panels()
 for g,ax in zip(GG,axs):
  labels=['Fixed','One look','Every 2','Every 1','D2','V3','Oracle']
  v=[max(float(r['tok_s']) for r in table[0] if r['method'].startswith('Fixed') and r['group']==g)]+[value(5,g,'S'+str(i)) for i in (0,4,3,14,17)]+[value(1,g,'Oracle')]
  b=ax.barh(labels,v,color=[pal[5],pal[5],pal[0],pal[0],pal[1],pal[1],pal[2]]);ax.invert_yaxis();ax.set_xlim(0,202);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=8);ax.set_xlabel('Replay throughput (tok/s)')
 save(f,1)
 f,axs=panels()
 for g,ax in zip(GG,axs):
  for j,mode in enumerate(['S3','S4','D2']):
   a=[r for r in table[1] if r['group']==g and r['mechanism']==mode]
   x=[int(r['parameters']) for r in a];v=[float(r['tok_s']) for r in a]
   ax.scatter(x,v,s=26,label=mode,marker=['o','s','^'][j],color=pal[j],alpha=.82)
   if j==0:
    for r,xx,y in zip(a,x,v):
     if r['feature'] in ['F0','F1a','F1b','F12']:ax.annotate(r['feature'],(xx,y),xytext=(-12,8) if r["feature"]=="F1a" else (3,7),textcoords='offset points',fontsize=8)
  ax.set_xscale('log');ax.set_ylim(131,146.5);ax.set_xlabel('Trainable coefficients');ax.set_ylabel('tok/s');ax.legend(loc='lower right',fontsize=8)
 save(f,2)
 f,axs=panels()
 for g,ax in zip(GG,axs):
  d=[r for r in csvin(w/'marginal_cost.csv') if r['group']==g]
  for j,(k,label0) in enumerate([('ms','Measured mean'),('linear_ms','Linear fit')]):
   ax.plot(z,np.mean(np.array([float(r[k]) for r in d]).reshape(4,15),0),['o-','--'][j],ms=3,color=pal[j],label=label0,lw=1.7)
  ax.set_xlabel('Final draft depth');ax.set_ylabel('Round cost (ms)');ax.legend()
 save(f,3)
 f,axs=panels()
 for g,ax in zip(GG,axs):
  for j in [0,1]:
   y=[value(4,g,f'refit_A{j}{l}') for l in [0,1]]
   ax.plot([0,1],y,'o-',color=pal[j],label=['Stop only','Early lock'][j])
   for a,b in enumerate(y):ax.text(a,b+.03,f'{b:.3f}',ha='center',va='bottom',fontsize=8)
  ax.set_xticks([0,1],['Step 1','Steps 1 or 2']);ax.set_xlim(-.25,1.25);ax.set_ylim(min(value(4,g,f'refit_A{j}{l}') for j in [0,1] for l in [0,1])-.26,max(value(4,g,f'refit_A{j}{l}') for j in [0,1] for l in [0,1])+.16);ax.set_ylabel('D2 refit (tok/s)');ax.legend(loc='lower left',ncol=2,fontsize=8)
 save(f,4)
 a=csvin(w/'pareto.csv');f,axs=plt.subplots(1,2,figsize=(8,3.3))
 for k,ax in zip(['checks','params'],axs):
  for j,fa in enumerate(['A','B']):
   b=[r for r in a if r['family']==fa]
   ax.scatter([float(r[k]) for r in b],[float(r['gm']) for r in b],s=20,color=pal[j],alpha=.7,label=('Single' if fa=='A' else 'Double'))
  b=sorted((r for r in a if r['frontier_'+k]=='True'),key=lambda r:float(r[k]))
  ax.plot([float(r[k]) for r in b],[float(r['gm']) for r in b],lw=1.4,color=pal[2],label='Frontier');ax.set_ylabel('Geometric mean (tok/s)');ax.set_xlabel('Checks / round' if k=='checks' else 'Trainable coefficients');ax.legend(fontsize=8,loc='lower right')
 save(f,5)
 f,axs=plt.subplots(2,2,figsize=(8.4,5.4),sharex=True,sharey=True)
 for col,g in enumerate(GG):
  for ix,fitname in enumerate(['fixed','refit']):
   ax=axs[ix,col];ax.set_title(g[5:]+'K  /  '+['Frozen actions','Refit'][ix])
   for j,m in enumerate(['S3','S4','S10','D2','V3']):
    ax.plot(costus,[value(8,g,f'{m}_{fitname}_{h}') for h in costus],color=pal[j],label=m,lw=1.5,ls=['-','-','--','-.',':'][j])
   ax.axvline(90,color='#94a3b8',lw=.7);ax.set_ylabel('tok/s');ax.set_xscale('symlog',linthresh=50);ax.set_xticks([0,50,100,200,500,1000],['0','50','100','200','500','1000'])
   if ix==1:ax.set_xlabel('Check price (µs)')
 axs[0,0].legend(fontsize=7,ncol=2,loc='lower left');save(f,6)
 f,axs=panels()
 for g,ax in zip(GG,axs):
  for j,m in enumerate(['Oracle','P10_A','P10_B','P10_C']):
   r=np.load(u/'baseline.npz')['Oracle'][I(g),0].astype(int) if j==0 else by(loadr(m),g)['k']
   ax.plot(z,np.bincount(r,minlength=16)[1:]/len(r)*100,'o-',ms=3,lw=1.4,color=pal[j],label=['Oracle','Lean','D2','V3'][j])
  ax.set_ylabel('Prefixes (%)');ax.set_xlabel('Final draft depth');ax.legend(ncol=2,fontsize=8)
 save(f,7)
 f,axs=panels()
 for g,ax in zip(GG,axs):
  xs=np.arange(3);keys=['P10_A','P10_B','P10_C'];a=[next(r for r in table[8] if r['by']=='all' and r['group']==g and r['method']==name) for name in keys]
  for j,k in enumerate(['missed','invalid','locked_excess']):
   ax.bar(xs+.23*(j-1),[float(r[k]) for r in a],width=.215,color=pal[j],label=['Missed','Rejected & later','Unneeded locked fill'][j])
  ax.set_xticks(xs,['Lean','D2','V3']);ax.set_ylabel('Tokens / prefix');ax.set_ylim(0,2.4);ax.legend(fontsize=7.5,loc='upper left')
 save(f,8)
 f,axs=panels()
 for g,ax in zip(GG,axs):
  for j,name in enumerate(['P10_A','P10_B','P10_C']):
   val=[r for r in table[8] if r['group']==g and r['by']=='L' and r['method']==name]
   ax.plot(range(6),[float(r['tok_s']) for r in val],'o-',ms=3,color=pal[j],label=['Lean','D2','V3'][j])
  ax.legend(fontsize=8);ax.set_xticks(range(6),['0','1–2','3–4','5–7','8–11','12–15']);ax.set_xlabel('Accepted chain at depth 15');ax.set_ylabel('tok/s')
 save(f,9)
 f,ax=plt.subplots(figsize=(9.3,3.3));ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,3.2)
 for j,items in enumerate([['Top-1 history','Survival scores','Cost table','Stop or look\none step ahead'],['F1 or F12','Survival scores','Cost table','D4 / D3 gains','Lock or buy\n1–2 tokens']]):
  y=2.12-j*1.53;color=pal[j];ax.text(.08,y+.63,['Lean controller  /  both lengths','Original V3  /  length-specific'][j],weight='bold',color=color,fontsize=10)
  for h,s in enumerate(items):
   x=.08+h*2
   ax.add_patch(FancyBboxPatch((x,y-.27),1.68,.54,boxstyle='round,pad=.05',fc=color,ec='none'))
   ax.text(x+.84,y,s,ha='center',va='center',color='white',fontsize=8.4)
   if h:ax.annotate('',xy=(x-.04,y),xytext=(x-.30,y),arrowprops=dict(arrowstyle='->',color='#2a3748',lw=1))
  ax.text(.08,y-.57,['If the recommended depth exceeds m + 1, observe one more draft and repeat.','The gain head decides whether to lock the chosen depth or pay for another observation.'][j],fontsize=8)
 save(f,10)
def tables():
 titles=['Reproduction','Feature ablation','Cost models','Lock and interval','Decision rules','Gain heads','Depth limits','Check price','Loss attribution','Transfer','Finalists','Future GPU confirmation']
 cols=['method prefixes tokens seconds tok_s','method dim1 dim14 parameters BCE Brier ECE length_MAE depth_MAE tok_s','method k_match k_abs depth committed ms control_us tok_s','method checks interval depth accepted committed invalid missed control_us tok_s','method predictors parameters checks interval depth committed control_us tok_s','method checks depth invalid miss_long committed tok_s','method Kmin Kmax first checks committed control_us tok_s','method checks depth committed control_us tok_s','method by bin prefixes missed invalid locked_excess price_MAE_us pred_MAE tok_s','method checks depth committed control_us tok_s','method parameters checks depth committed control_us tok_s vs_V3_pct','method independent_eligible fork natural stress repeats cap']
 for idx,(name,rows) in enumerate(zip(names,table)):
  with PdfPages(tt/(name+'.pdf')) as pdf:
   page=0
   for g in GG:
    rr=[r for r in rows if r['group']==g]
    for s in range(0,len(rr),32):
     a=rr[s:s+32];page+=1;cols0=cols[idx].split()
     aliases=dict(method='Method',independent_eligible='Unseen',length_MAE='L MAE',depth_MAE='k MAE',parameters='Params',predictors='Heads',committed='Commit',control_us='Check µs',tok_s='tok/s',price_MAE_us='Cost MAE µs',pred_MAE='N MAE',locked_excess='Fill waste',vs_V3_pct='vs V3 %')
     f,ax=plt.subplots(figsize=(11.6,.29*len(a)+1.35));ax.axis('off')
     widths=np.array([max(8,len(aliases.get(k,k)),max(len(v[k]) for v in a)) for k in cols0]);widths=widths/widths.sum()
     ax.set_title(f'Table {idx+1}   /   {titles[idx]}     ·     {g[5:]}K     ·     {s+1}–{s+len(a)} of {len(rr)}',fontsize=12,pad=12)
     tab=ax.table(cellText=[[r[k] or '—' for k in cols0] for r in a],colLabels=[aliases.get(k,k) for k in cols0],colWidths=widths,cellLoc='right',bbox=[0,0,1,1])
     tab.auto_set_font_size(False);tab.set_fontsize(8.5)
     for (i,h),cell in tab.get_celld().items():
      cell.set_facecolor('#17324b' if not i else ('#ecf2f8' if i%2 else 'white'));cell.set_linewidth(0);cell.set_text_props(color='white' if not i else '#12304a',ha='left' if not h else 'right')
     f.tight_layout();pdf.savefig(f,bbox_inches='tight');f.savefig(tt/f'{name}_{page:02d}.png',dpi=145,bbox_inches='tight');plt.close(f)
if __name__=='__main__':figs();tables()
