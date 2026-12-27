"""Render article Figure 4 from checked decomposition.csv. Only for optional redraw."""
from pathlib import Path
import sys,csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
path=Path(__file__).resolve().parent
src=list(csv.DictReader((path.parent/'angle108/decomposition.csv').open(encoding='utf-8-sig')))
order='BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID'.split()
labels='BANK HWU SNIPS QIC Cure SOF MICCS ACID Mean'.split()
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.linewidth':.6,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7.15,2.82))
fig.subplots_adjust(left=.096,right=.829,bottom=.159,top=.78,wspace=.72)
ink='#162d42';orange='#d17523';blue='#17628c'
for ax,s,title in zip(axes,('full','cap10'),('(a)  Full','(b)  Cap-10')):
    z=[next(r for r in src if r['catalog']==d and r['setting']==s) for d in order]
    arr=np.array([[float(row[k]) for k in ['angle','plane','rank','refit','joint']] for row in z])
    assert np.max(abs(arr[:,:4].sum(1)-arr[:,4]))<1.e-8
    a,p,b,c,r=np.vstack([arr,arr.mean(0)]).T
    y=np.arange(9,dtype=float);y[-1]+=.3
    ax.set(xlim=(75,100),ylim=(9,-.6),xticks=range(75,101,5))
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d5dfe4',lw=.54)
    for side in ('left','right','top'):ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#8b9aa4')
    ax.set_yticks(y,labels if s=='full' else ['']*9)
    ax.tick_params(axis='both',length=0,pad=3,colors=ink)
    ax.axhline(7.65,color='#8b9aa4',lw=.65)
    ax.barh(y,p,left=a,height=.45,color="#798c64")
    ax.barh(y,b,left=a+p,height=.45,color=blue)
    ax.barh(y,c,left=a+p+b,height=.45,color=orange)
    ax.scatter(a,y,s=12,facecolor='white',edgecolor=ink,lw=.85,zorder=3)
    ax.scatter(r,y,s=12,facecolor=ink,edgecolor=ink,lw=.25,zorder=3)
    for i,(xx,yy) in enumerate(zip(r,y)):
        ax.text(101.25,yy,f'{xx:.2f}',ha='left',va='center',fontsize=8,color=ink,weight='bold' if i==8 else 'normal',clip_on=False)
        ax.text(107.6,yy,f'{p[i]:.4f}',ha='left',va='center',fontsize=7.8,color=ink,weight='bold' if i==8 else 'normal',clip_on=False)
    ax.set_title(title,color=ink,fontweight='bold',pad=5,fontsize=9.2,loc='left')
    ax.text(1.04,1.03,'Fit (%)',transform=ax.transAxes,fontsize=8,color=ink)
    ax.text(1.29,1.03,'Plane (pp)',transform=ax.transAxes,fontsize=7.6,color=ink)
    ax.set_xlabel('Fraction of optimal gain (%)',labelpad=3,color=ink,fontsize=8.5)
axes[0].get_yticklabels()[-1].set_weight('bold')
fig.legend(handles=[Line2D([],[],marker='o',markersize=4,mfc='white',mec=ink,lw=0,label=r'Optimal angle bound $\kappa_{v_*}$'),Patch(facecolor=blue,label='Selection gap'),Patch(facecolor=orange,label='Refit'),Line2D([],[],marker='o',mec=ink,mfc=ink,markersize=4,lw=0,label='Retained gain')],ncol=4,bbox_to_anchor=(.5,.992),loc='upper center',frameon=False,fontsize=8.6,columnspacing=2.2,handletextpad=.45,handlelength=1.15,borderaxespad=0)
fig.savefig(sys.argv[1] if len(sys.argv)>1 else 'retention.pdf',metadata={'CreationDate':None,'ModDate':None})
