"""Main figure, fixed five-token target, all eligible P1 rounds."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
root=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':'#253746',
                     'text.color':'#203749','axes.edgecolor':'#B3C1CA','xtick.color':'#435766',
                     'ytick.color':'#435766','pdf.fonttype':42,'axes.linewidth':.7,
                     'axes.spines.top':False, 'axes.spines.right':False})
styles={
    '9B 8K':('#3473A9','o','-'),
    '9B 32K':('#C0744E','s','-'),
    '4B 8K':('#429988','^',(0,(4,2))),
    '4B 32K':('#8870A8','D',(0,(4,2)))
}
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
fig.subplots_adjust(left=.065,bottom=.28,right=.975,top=.855,wspace=.22)
for j,(ax,name) in enumerate(zip(axes,['auroc','brier'])):
    with (root/(name+'.csv')).open(encoding='utf8') as fp:
        for i,row in enumerate(csv.DictReader(fp)):
            label=row['model']+' '+row['context']
            color,mk,ls=styles[label]
            ax.plot([1,2,3,4],[float(row[f'm{m}']) for m in range(1,5)],
                    label=label,ls=ls,color=color,lw=1.8,marker=mk,ms=(6.3 if i<2 else 6.0),
                    mfc='white' if i<2 else color, mec=color if i<2 else 'white',mew=1.5 if i<2 else .65)
    ax.set_xticks([1,2,3,4])
    ax.set_xlim(.87,4.13)
    ax.set_yticks([.86,.88,.90,.92,.94,.96,.98] if j==0 else [.06,.08,.10,.12,.14,.16,.18])
    ax.set_ylim((.852,.981) if j==0 else (.052,.181))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDE4E7',lw=.65)
    ax.tick_params(length=0,pad=6)
    ax.set_title(['(a) AUROC vs. Observed Draft Depth','(b) Brier Score vs. Observed Draft Depth'][j],
                 fontsize=11,loc='left',fontweight='semibold',pad=11)
    ax.set_xlabel('Observed draft depth (m)',labelpad=5)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.512,.009),
           ncol=4,frameon=False,columnspacing=2.2,handlelength=2.7)
fig.savefig(root/'figure_dap_dynamic.pdf',metadata={'Title':'DraftLatch | Fixed five-token target on SPEED-Bench development requests','CreationDate':None})
fig.savefig(root/'figure_dap_dynamic.png',dpi=420)
plt.close(fig)

