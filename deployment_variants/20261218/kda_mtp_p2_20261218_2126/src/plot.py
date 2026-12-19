"""Headless deterministic figures with embedded dataset labels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tables import *
colors=['#00796b','#2358a8','#d96627','#7e3f98']
def draw():
 rows=load('T3.csv');cells=sorted({r['cell'] for r in rows if r['cell']!='all'})
 fixed=load('T4_curve.csv');chain=load('T6_survival.csv');oracle=load('T5.csv');selection=load('T6_best_segments.csv')
 for name,title,unit,mode in [('depth','Observed natural decode throughput','committed tokens/s',0),('time','Matched prefix costs','ms / round',1),('accept','Survival through draft position j','P(L >= j)',2),('oracle','Local upper bounds vs. best fixed','throughput / best fixed',3),('choice','Optimal depth under the ratio objective','share of prefixes',4)]:
  fig,ax=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
  for i,c in enumerate(cells):
   z=ax.flat[i];z.set_title(c.replace('-',' · '),fontsize=11,loc='left',fontweight='bold');z.spines[['right','top']].set_visible(False);z.grid(axis='y',alpha=.22);z.set_ylabel(unit,fontsize=9)
   if mode==0:
    s=sorted([v for v in rows if v['cell']==c and v['method'].startswith('B')],key=lambda v:int(v['k']))
    z.plot([int(v['k']) for v in s],[float(v['tok_s']) for v in s],'.-',color=colors[i])
    z.axhline(float(next(v['tok_s'] for v in rows if v['cell']==c and v['method']=='A1')),ls='--',lw=1,color='#273747',label='A1')
    z.legend(frameon=False)
   elif mode==1:
    for key,field,label in [('wall','ms','Wall'),('target','proposal_ms','Propose'),('target','target_ms','Verify'),('target','commit_ms','Fold'),('target','extend_ms','Extend'),('target','accept_ms','Accept')]:
     q=sorted([r for r in fixed if r['cell']==c and r['cost']==key],key=lambda v:int(v['k']))
     z.plot([int(v['k']) for v in q],[float(v[field]) for v in q],'.-',lw=1,label=label)
    z.legend(ncol=2,frameon=False,fontsize=7)
   elif mode==2:
    q=[v for v in chain if v['cell']==c and v['k']=='15']
    z.plot([int(v['position']) for v in q],[float(v['survival']) for v in q],'.-',color=colors[i]);z.set_ylim(0,1.03)
   elif mode==3:
    q=[v for v in oracle if v['cell']==c and v['view']=='strict']
    base=float(q[1]['held_tok_s'])
    for offset,field,label,clr in [(-.18,'vs_fixed','In sample',colors[i]),(.18,'held_tok_s','Held clocks','#88a0a7')]:
     z.bar(np.arange(4)+offset,[float(r[field])/(base if offset>0 else 1) for r in q],width=.35,color=clr,label=label)
    z.set_xticks(range(4),['k=3','Fixed','Request','Round']);z.legend(frameon=False,fontsize=8);z.axhline(1,ls='--',color='#273747',lw=1)
   else:
    q=[v for v in selection if v['cell']==c];z.bar([v['start']+'–'+v['end'] for v in q],[float(v['rate']) for v in q],color=colors[i]);z.set_ylim(0,1)
   if mode<3:z.set_xticks([1,3,5,7,9,11,13,15]);z.set_xlabel('k' if mode!=2 else 'j')
  fig.suptitle('Ling-3.0-tiny  /  '+title+'  ·  RTX 4090, TP1, batch 1',fontsize=13)
  fig.savefig(root/(name+'.png'),dpi=155,metadata={'Software':'KDA P2'});plt.close(fig)
if __name__=='__main__':draw()
