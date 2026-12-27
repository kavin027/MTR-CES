"""Regenerate Fig. 3 from the archived MICCS Cap-10 aggregates."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = Path(__file__).resolve().parent
def read(f):
    with (path/f).open(encoding="utf8",newline="") as z:
        return list(csv.DictReader(z))
q=read('quartiles.csv')
terms={r['lost_by']:r for r in read('margin_terms.csv')
       if (r['comparator'],r['budget'],r['subset'])==('N','cap10','both')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.2,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,
                     'axes.labelpad':5.0,'hatch.linewidth':.6,'axes.unicode_minus':True})
fig, ax = plt.subplots(1,2,figsize=(8.25,3.00),gridspec_kw={'width_ratios':[1.16,1]})
fig.subplots_adjust(left=.069,right=.993,bottom=.217,top=.753,wspace=.24)
ink='#152f42'
for k,axis in enumerate(ax):
    axis.set_axisbelow(True)
    axis.grid(axis='y',color='#d8e0e5',lw=.62)
    axis.tick_params(axis='x',length=0,pad=5,labelsize=10)
    axis.tick_params(axis='y',length=2.6,pad=3,color='#496579',labelsize=9.6)
    axis.spines['left'].set_color('#496579')
    axis.spines['bottom'].set_color('#496579')
    axis.set_ylim(0, [23.7,133][k])
    axis.set_yticks(([0,5,10,15,20],[0,30,60,90,120])[k])
    axis.set_title(['(a) Loss rate by edge margin (%)','(b) Largest term in each reversal'][k],
                    fontsize=10.8,weight='bold',color=ink,loc='left',pad=6.5)
    axis.set_xticks(range([4,3][k]),[['Lowest\n1,017','2nd\n1,016','3rd\n1,016','Highest\n1,016'],
                           ['Initial\nmargin','Reference\ngain','Rival gain\navoided']][k])
    axis.set_xlim(-.51,[3.51,2.51][k])
    for i,(x,color,style,name) in enumerate([('N','#006994','','Nearest (N)'),('R','#be4c06','///','CES (R)')]):
        vals=([100*(int(row[x+'_lost_only'])+int(row['both_lost']))/int(row['n']) for row in q] if k==0
              else [int(terms[x][v]) for v in ('initial','reference','rival')])
        bars=axis.bar(np.arange(len(vals))+.186*(2*i-1),vals,width=.334,color=color,
                      hatch=style,edgecolor='white',linewidth=0,label=name)
        for v,bar in zip(vals,bars):
            t=f"{v:.1f}" if k==0 and v>0 else str(int(v))
            axis.annotate(t,(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,2),
                          textcoords='offset points',ha='center',va='bottom',size=9.5,color='#182d3a')
    handles,labels=axis.get_legend_handles_labels()
    axis.legend(handles,labels if k==0 else ['Only N lost (147)','Only R lost (59)'],frameon=False,
                ncol=2,loc='lower center',bbox_to_anchor=(.5,1.173),fontsize=9.65,borderaxespad=.05,
                columnspacing=1.15,handlelength=1.3,handletextpad=.42)
ax[0].set_xlabel('Margin quartile and group size',fontsize=9.7)
ax[1].set_xlabel('Counts by term favoring the correct selector',fontsize=9.7)
fig.savefig(path/'margins.pdf',metadata={'CreationDate':None,'Title':'Edge margins and changes in correctness on MICCS Cap-10'})
