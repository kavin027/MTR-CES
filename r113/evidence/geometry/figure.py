"""Plot the mean fraction of the best possible third-vertex gain on mismatched indices."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parent
with (folder/'decision-check.csv').open(encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
assert [(r['panel'],r['setting']) for r in rows] == [(p,s) for p in ('Six','MICCS') for s in ('full','cap10')]
mpl.rcParams.update({'font.size':10.5,'pdf.fonttype':42,'font.family':'DejaVu Sans',
                     'axes.linewidth':0.65,'text.color':'#162f40','axes.labelcolor':'#162f40'})
fig = plt.figure(figsize=(8.6,3.06))
ax = fig.add_axes([.274,.213,.602,.586])
ax.set_xlim(83,100.45)
ax.set_ylim(-.53,3.55)
colors=['#4b5660','#b44710','#006b95']
names=['Angle lower bound','Sequential fit','Joint fit']
symbols=['D','s','o']
handles=[Line2D([],[],marker=m,color=c,markersize=6.5,lw=0,label=name) for m,c,name in zip(symbols,colors,names)]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.526,1.006),frameon=False,
           ncol=3,handletextpad=.1,columnspacing=1.45,fontsize=10.8)
for x,t in [(-.435,'Catalogs'),(-.257,'Setting'),(-.038,'Pairs'),(1.117,'Refit')]:
    ax.text(x,3.72,t,ha='left' if x<-.15 else 'right',va='center',fontsize=10.15,weight='bold',
            transform=ax.get_yaxis_transform())
ax.axhline(1.5,color='#b5c2ca',lw=.75,xmin=-.436,xmax=1.137,clip_on=False)
for j,r in enumerate(rows):
    y=3-j
    a,b,c=[float(r['mean_'+x+'_pct']) for x in ('bound','sequential','joint')]
    for x,t in [(-.435,r['panel']),(-.257,{'full':'Full','cap10':'Cap-10'}[r['setting']]),
                (-.038,format(int(r['different_third']),',')),(1.117,f'+{c-b:.2f}')]:
        ax.text(x,y,t,ha='left' if x<-.15 else 'right',va='center',
                transform=ax.get_yaxis_transform(),fontsize=10.2,
                weight='bold' if x>1 else 'normal', color=colors[2] if x>1 else '#162f40')
    ax.plot([a,c],[y,y],color='#9aaebb',lw=1.6,zorder=2)
    for k,(x,offset,align) in enumerate([(a,(-6,0),'right'),(b,(0,10),'center'),(c,(6,0),'left')]):
        ax.scatter([x],[y],s=43,marker=symbols[k],facecolor=colors[k],edgecolor='white',lw=.7,zorder=4)
        ax.annotate(f'{x:.2f}',(x,y),xytext=offset,textcoords='offset points',
                    ha=align,va='center',color=colors[k],fontsize=10.2,weight='bold' if k==2 else 'normal')
ax.spines[['top','left','right']].set_visible(False)
ax.spines['bottom'].set_color('#81929d')
ax.set_yticks([])
ax.set_xticks([85,88,91,94,97,100])
ax.tick_params(axis='x',color='#81929d',labelcolor='#344858',length=3,labelsize=10)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#dce4e8',lw=.72)
ax.set_xlabel('Mean share of optimal third-vertex gain (%)',labelpad=4.3,fontsize=10.8)
fig.savefig(folder/'retention.pdf',metadata={'CreationDate':None,'Creator':'MTR-CES'})
plt.close(fig)
