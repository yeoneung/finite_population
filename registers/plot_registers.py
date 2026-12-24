"""Plot Figure 2 from registers.csv. Requires matplotlib 3.11.1."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FixedFormatter
import numpy as np

here=Path(__file__).resolve().parent
with (here/'registers.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['steps']=='1024' and r['case']=='baseline']
assert len(rows)==19
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9.5,
                      'axes.edgecolor':'#576475','axes.linewidth':.7,
                      'text.color':'#172F46','axes.labelcolor':'#172F46',
                      'xtick.color':'#34495B','ytick.color':'#34495B',
                      'axes.spines.right':False,'axes.spines.top':False})
fig,ax=plt.subplots(1,2,figsize=(8.05,3.11))
fig.subplots_adjust(left=.081,right=.983,bottom=.195,top=.742,wspace=.27)
bits=np.arange(9)
for a in ax:
    a.set_axisbelow(True)
    a.grid(which='major',axis='y',color='#D6DFE6',lw=.6)
    a.set_xlim(-.22,8.22)
    a.set_xticks(bits)
    a.tick_params(length=2.6,width=.65,pad=3.2)
    a.set_xlabel('Register size (bits)',labelpad=4)
ax[0].set_ylim(.345,.574)
ax[0].set_yticks([.35,.40,.45,.5,.55])
ax[1].set_ylim(.019,1.95)
ax[1].set_yscale('log')
ax[1].yaxis.set_major_locator(FixedLocator([.025,.05,.1,.2,.4,.8,1.5]))
ax[1].yaxis.set_major_formatter(FixedFormatter(['0.025','0.05','0.1','0.2','0.4','0.8','1.5']))
ax[1].minorticks_off()
ax[0].set_title('(a)  Mean delivery per hold',loc='left',fontsize=10.2,weight='bold',pad=10)
ax[1].set_title('(b)  Peak absolute command error',loc='left',fontsize=10.2,weight='bold',pad=10)
full=float(rows[-1]['delivery'])
ax[0].axhline(full,c='#34495B',ls=(0,(1.5,2)),lw=1.5)
colors=['#984512','#006D78']
markers=['s','o']
lines=[]
for i,rule in enumerate(['fixed','time']):
    r=[row for row in rows if row['rule']==rule]
    assert [int(a['bits']) for a in r]==list(bits)
    opts=dict(color=colors[i],marker=markers[i],lw=1.7,
              mfc=('white' if i==0 else colors[i]),mew=1.05,ms=(5 if i==0 else 4))
    def get(name):return np.array([float(v[name])for v in r])
    lines+=ax[0].plot(bits,get('delivery'),**opts)
    ax[1].plot(bits,get('bound'),color=colors[i],ls='--',lw=1.45,zorder=1)
    ax[1].plot(bits,get('max_peak'),**opts)
ls=lines+[Line2D([],[],ls=(0,(1.5,2)),lw=1.5,color='#34495B'),Line2D([],[],color='#34495B',ls='--',lw=1.45)]
fig.legend(ls,['Fixed grid','Time-dependent grid','Unrounded (a)','Upper bounds (b)'],
           loc='upper center',ncol=4,frameon=False,fontsize=9.6,handlelength=2.1,
           bbox_to_anchor=(.515,1.01),columnspacing=1.7,handletextpad=.55)
fig.savefig(here/'registers.pdf',metadata={'Creator':'Matplotlib','Title':'Finite register performance in group B',
    'Author':'Hyuk Jun Kweon and Yeoneung Kim','CreationDate':None,'ModDate':None})
plt.close(fig)