"""Regenerate the figure using only the published 4B summaries. Optional dependency matplotlib."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from windows import read,root
p=root/'tables'
x={(r['scope'],r['method']):float(r['decode_tps']) for r in read(p/'4B/rates.csv')if r['cap']=='4096'}
plt.rcParams.update({'pdf.fonttype':42,'font.sans-serif':['DejaVu Sans'],'text.color':'#152f4c','xtick.color':'#344c60','ytick.color':'#344c60'})
fig,axs=plt.subplots(2,2,figsize=(10.2,6.3),sharex=True,sharey=True)
fig.subplots_adjust(left=.085,right=.965,bottom=.13,top=.80,wspace=.12,hspace=.32)
fig.text(.085,.93,'Qwen3.5-4B   /   Draft depth and decode throughput',size=16,weight='bold')
fig.text(.085,.876,'32 matched development prompts     •     8 per panel     •     Natural EOS, up to 4,096 new tokens',size=10)
for i,(ax,g)in enumerate(zip(axs.flat,['low_8K','low_32K','high_8K','high_32K'])):
 k=range(1,16);y=[x[g,'Fixed-'+str(j)]for j in k]; j=y.index(max(y))+1; m=x[g,'M1'];cv=x[g,'CV15']
 ax.grid(axis='y',alpha=.23)
 ax.set_xlim(.65,15.35);ax.set_ylim(100,280);ax.set_xticks([1,3,5,7,9,11,13,15]);ax.yaxis.set_major_locator(MultipleLocator(40))
 ax.tick_params(which='both',length=0,labelsize=9,pad=4)
 ax.set_title(g.split('_')[0].capitalize()+' entropy   /   '+g.split('_')[1],loc='left',fontsize=11,fontweight='bold',pad=4)
 ax.plot(k,y,color='#26476e',marker='o',lw=2,ms=4,zorder=4,label='Native fixed depth')
 ax.axhline(m,lw=2.1,color='#008172',label='C5-11 (M1)')
 ax.axhline(cv,ls='--',lw=1.6,color='#c36322',label='Out-of-fold fixed (CV15)')
 ax.text(15,m+3,f'{m:.1f}',color='#008172',horizontalalignment='right',weight='bold',fontsize=9)
 ax.annotate('k='+str(j),xy=(j,max(y)),xytext=(0,-17),textcoords='offset points',ha='center',fontsize=9)
 for s in ax.spines.values():s.set_visible(False)
 if i%2==0:ax.set_ylabel('Decode tok/s',fontsize=10)
 if i>=2:ax.set_xlabel('Draft tokens per round',fontsize=10)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=10,frameon=False,bbox_to_anchor=(.5,-.005))
for ext in ('png','pdf'):fig.savefig(p/'paper'/('fixed_curve.'+ext),dpi=175,bbox_inches='tight')
