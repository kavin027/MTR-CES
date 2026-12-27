"""Figures 4 and 5. Usage: python -B figures.py OUTPUT_DIRECTORY"""
from replay import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
ink='#162e40';grey='#536977';grid='#d6e0e5';blue='#006994';red='#b74608';pale='#e3eaf0'
names=DS+['Average']; meta={'CreationDate':None,'ModDate':None}
def area(ax,s,start,end):
    ax.set_ylim(8.65,-.65);ax.set_xlim(start,end)
    ax.set_yticks(np.arange(9),[SHORT[v] for v in names],color=ink)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_title(('(a) Full registration' if s=='full' else '(b) Cap-10 registration'),color=ink,loc='left',fontsize=11,weight='bold',pad=9)
    ax.axhspan(7.52,8.53,facecolor='#eff5f7',zorder=0)
    ax.axhline(7.51,color='#adc2cc',lw=.8)
    ax.tick_params(length=0,pad=5,colors=ink)
    ax.grid(axis='x',lw=.6,color=grid)
    ax.set_axisbelow(True)
fig,axs=plt.subplots(1,2,figsize=(10,4.42))
fig.subplots_adjust(left=.10,right=.975,bottom=.155,top=.815,wspace=.33)
g={keys(r):r for r in read('certificates.csv')}
marks=[('angle','Bound',grey,'v'),('sequential','Sequential fit',red,'s'),('joint','Joint fit',blue,'o')]
for ax,s in zip(axs,SET):
    area(ax,s,68,101)
    ax.set_xticks(np.arange(70,101,5))
    for i,t in enumerate(names):
        row=g[t,s]
        a,b,c=[float(row[v[0]]) for v in marks]
        ax.plot([a,c],[i,i],lw=1.6,color='#90a6b3',zorder=2)
        for key,lab,col,m in marks:
            ax.scatter(float(row[key]),i,s=36,marker=m,fc=col,ec='white',lw=.55,zorder=4)
        ax.text(102.0,i,'+'+format(c-b,'.2f'),va='center',ha='left',fontsize=9,color=blue,weight='bold' if i==8 else 'normal')
    ax.text(102.,-1,'Refit',color=blue,fontsize=9,ha='left',va='center')
fig.subplots_adjust(right=.928,wspace=.47)
fig.legend([Line2D([],[],color=c,marker=m,lw=0,markersize=7) for _,l,c,m in marks],[l for _,l,c,m in marks],loc='upper center',ncol=3,frameon=False)
fig.text(.5,.032,'Mean share of the best possible third-vertex gain (%)',color=ink,ha='center')
fig.savefig(out/'retention.pdf',metadata=meta);plt.close(fig)
rows=read('intents.csv')
fig,axs=plt.subplots(1,2,figsize=(10,5.42))
fig.subplots_adjust(left=.10,right=.98,bottom=.115,top=.857,wspace=.32)
for ax,s in zip(axs,SET):
    area(ax,s,0,100)
    for j,t in enumerate(names):
        for k,(c,lab) in enumerate([('NT','N'),('FT','F')]):
            y=j+(k-.5)*.38
            match=[r for r in rows if (t=='Average' or r['dataset']==t) and r['reference']==c and r['setting']==s]
            values=[mean(100*int(r[u])/int(r['intents']) for r in match) for u in ('higher','equal','lower')]
            assert abs(sum(values)-100)<1e-8
            x=0
            for v,color in zip(values,[blue,'#dae3e9',red]):
                ax.barh(y,v,left=x,height=.33,color=color,linewidth=0,zorder=2)
                if v>=12:ax.text(x+v/2,y,str(int(round(v))),ha='center',va='center',fontsize=8.4,color=ink if color=='#dae3e9' else 'white')
                x+=v
            ax.text(-1.3,y,lab,fontsize=8.2,color=ink,ha='right',va='center')
    ax.tick_params(axis='y',pad=18)
    ax.set_xticks(range(0,101,20))
fig.legend([Patch(facecolor=c) for c in (blue,'#dae3e9',red)],['Higher recall','Same recall','Lower recall'],loc='upper center',ncol=3,frameon=False)
fig.text(.5,.023,'Share of evaluated intents (%)',color=ink,ha='center')
fig.savefig(out/'classrecall.pdf',metadata=meta);plt.close(fig)
