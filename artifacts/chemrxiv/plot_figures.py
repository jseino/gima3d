"""Regenerate the GIMA-3D manuscript plots from their tabulated values.

Run python plot_figures.py with Python 3, matplotlib, numpy and pandas.
The CSV files are read from data/ next to this script. Figure 1 is a schematic.
"""

from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GROUPS = ['base_even', 'global', 'fixed_polarity', 'bond_polarity', 'graph3d',
          'angles', 'polar_joint3', 'torsion_even_odd', 'gasteiger']
NAMES = ['Local geometry', 'Global shape', 'Fixed atomic polarity', 'Bond polarity',
         'Graph-conditioned distances', 'Bond angles', 'Polar three-body', 'Dihedral', 'Charges']
TARGETS = ['mu', 'alpha', 'gap', 'U0', 'Cv']
SHORT = [r'$\mu$', r'$\alpha$', 'Gap', r'$U_0^{\mathrm{corr}}$', r'$C_V$']
UNITS = ['D',r'bohr$^3$', 'meV', 'meV', r'cal mol$^{-1}$ K$^{-1}$']
METHODS = ['GIMA-3D','SOAP','MBTR','HDAD-adapted','MBDF','RDKit-All','RDKit-FP+2D','ViSNet']
PALETTE = dict(zip(METHODS,['#006D77','#4F6997','#577D43','#916042',
                             '#9270A2','#BD8552','#7C858B','#C14343']))
SEEDS = [11,22,33,42,55]
TEAL = PALETTE['GIMA-3D']
DARK = '#15191b'
mpl.rcParams.update({
    'font.family':'sans-serif', 'font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],
    'font.size':8.5, 'axes.labelsize':8.6, 'axes.titlesize':9.6, 'axes.titleweight':'bold',
    'axes.titlepad':5, 'axes.labelpad':3, 'xtick.labelsize':7.7, 'ytick.labelsize':7.7,
    'xtick.direction':'in', 'ytick.direction':'in', 'xtick.top':True, 'ytick.right':True,
    'xtick.major.size':3, 'ytick.major.size':3, 'xtick.minor.size':1.6, 'ytick.minor.size':1.6,
    'xtick.major.width':.65, 'ytick.major.width':.65, 'xtick.minor.width':.52, 'ytick.minor.width':.52,
    'xtick.major.pad':3.6, 'ytick.major.pad':3.6, 'axes.edgecolor':'black',
    'axes.linewidth':.72, 'axes.spines.top':True, 'axes.spines.right':True,
    'axes.spines.bottom':True, 'axes.spines.left':True, 'axes.axisbelow':True,
    'grid.color':'#dedede', 'grid.linewidth':.45, 'pdf.fonttype':42, 'ps.fonttype':42,
    'savefig.facecolor':'white','savefig.dpi':600,'figure.constrained_layout.w_pad':.052,
    'figure.constrained_layout.h_pad':.055,'figure.constrained_layout.hspace':.028,
    'figure.constrained_layout.wspace':.025,
})

def read(stem):
    return pd.read_csv(HERE/'data'/(stem+'.csv'),float_precision='round_trip')

def frame(ax, size=3):
    for spine in ax.spines.values():
        spine.set(visible=True,edgecolor='black',linewidth=.72)
    ax.tick_params(axis='both',which='both',direction='in',top=True,right=True,
                   bottom=True,left=True,length=size,labeltop=False,labelright=False)

def colorbar_ticks(bar,horizontal=False):
    bar.ax.set_axisbelow(False)
    bar.outline.set(linewidth=.67,edgecolor='black')
    bar.ax.tick_params(axis='x' if horizontal else 'y',direction='in',which='both',
                       length=2.9,labelsize=7.4,pad=3,**(
                         {'top':True,'bottom':True} if horizontal else {'left':True,'right':True}))
    bar.ax.tick_params(which='minor',length=1.65)

def save(fig, number):
    # Use one layout for the print and bitmap versions.
    fig.canvas.draw()
    fig.set_layout_engine('none')
    stem = HERE/f'Figure{number}'
    fig.savefig(stem.with_suffix('.pdf'), metadata={'Title':f'GIMA-3D Figure {number}'})
    fig.savefig(stem.with_suffix('.png'),dpi=600)
    plt.close(fig)

def responses():
    tau=1e-7
    order=['all']+GROUPS
    values, fractions=[read(f'Figure2{k}').set_index('group').loc[order].to_numpy()
                       for k in ('a_median','b_fraction')]
    fig,axs=plt.subplots(1,2,figsize=(7.2,4.27),layout='constrained')
    cm=plt.get_cmap('viridis').copy()
    cm.set_bad('#F0F1F2')
    img=axs[0].imshow(np.ma.masked_less_equal(values,tau),norm=LogNorm(.002,.6),
                      cmap=cm,aspect='auto',interpolation='nearest')
    img2=axs[1].imshow(fractions,vmin=0,vmax=1,cmap='Blues',aspect='auto',interpolation='nearest')
    for k,a in enumerate(axs):
        a.set_xticks(range(5),['Noise','Stretch','Bend','Torsion','Mirror'],
                     rotation=33,ha='right',rotation_mode='anchor',fontsize=8)
        a.set_yticks(range(10),['All features']+NAMES if not k else ['']*10,fontsize=8)
        a.set_title(['(a) Median standardized RMS','(b) Responsive molecules (%)'][k],loc='left')
        frame(a,2.3)
    for (i,j),val in np.ndenumerate(values):
        f=fractions[i,j]
        atext=r'$\leq\!\tau$' if val<=tau else f'{val:.3f}'
        btext=f'{100*f:.0f}' if f in (0,1) else f'{100*f:.1f}'
        axs[0].text(j,i,atext,ha='center',va='center',fontsize=7.8,
                    color='white' if tau<val<.09 else DARK)
        axs[1].text(j,i,btext,ha='center',va='center',fontsize=7.8,
                    color='white' if f>.55 else DARK)
    opts=dict(orientation='horizontal',pad=.037,shrink=.85,aspect=19)
    cb=fig.colorbar(img,ax=axs[0],**opts)
    cb2=fig.colorbar(img2,ax=axs[1],ticks=[0,.5,1],**opts)
    cb2.set_ticks([0,.5,1],labels=['0','50','100'])
    for bar in [cb,cb2]:
        colorbar_ticks(bar,horizontal=True)
    save(fig,2)

def cumulative():
    df=read('Figure3')
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.27),layout='constrained')
    panels=['GIMA-3D','MBTR','HDAD-adapted','MBDF','RDKit-All','SOAP']
    yticks=[np.arange(5)*.05,np.arange(5)*.05,np.arange(4)*.2,
            np.arange(5)*.005,np.arange(4)*.05,np.arange(6)*.05]
    xticks=[[1500,1750,2000,2250,2500,2750],[500,1000,1500,2000,2500],[1000,2000,3000,4000,5000],
            [100,150,200],[2300,2400,2500,2600],[840]]
    for j,(a,m) in enumerate(zip(axs.flat,panels)):
        t=df[df.method==m]
        x=t.n_columns.to_numpy()
        y=t.torsion_amplitude_median.to_numpy()
        pad=.069*np.ptp(x) if len(x)>1 else x[0]*.12
        a.plot(x,y,'o-',color=PALETTE[m],lw=1.36,ms=4.35,mec='white',mew=.36,zorder=3)
        a.set_title(f'({chr(97+j)}) {m}',loc='left')
        a.set_xticks(xticks[j])
        a.set_yticks(yticks[j])
        a.yaxis.set_major_formatter(FormatStrFormatter('%.3f' if j==3 else '%.1f' if j==2 else '%.2f'))
        a.set_xlim(x.min()-pad,x.max()+pad)
        # A small margin keeps a response at zero visible in panel (e).
        a.set_ylim(-.008 if j==4 else 0,y.max()*1.108)
        a.set_xlabel('Retained features')
        a.set_ylabel('Median torsion amplitude')
        a.grid(axis='y')
        frame(a)
        if m=='GIMA-3D':
            pt=t.loc[t.stage=='S8_torsion_even_odd'].iloc[0]
            a.annotate('+ Dihedral',xy=(pt.n_columns,pt.torsion_amplitude_median),
                       xytext=(.35,.73),textcoords='axes fraction',fontsize=7.5,
                       ha='center',va='center',
                       arrowprops={'arrowstyle':'->','lw':.72,'shrinkB':2.5})
    save(fig,3)

def predictions():
    d=read('Figure4')
    fig,axs=plt.subplots(2,3,figsize=(7.2,5.29),layout='constrained')
    axs[1,2].axis('off')
    for j,(a,t) in enumerate(zip(axs.flat,TARGETS)):
        for i,m in enumerate(METHODS):
            sample=d[(d.method==m)&(d.target==t)].sort_values('seed')
            assert sample.seed.tolist()==([42] if i==7 else SEEDS)
            x=sample.mae
            a.errorbar(x.mean(),i,xerr=x.std(ddof=1) if i<7 else None,
                       fmt='D' if i==7 else 'o',color=PALETTE[m],
                       ms=3.9,elinewidth=.91,capsize=1.95,capthick=.87)
        a.set_title(f'({chr(97+j)})',loc='left')
        a.set_xlabel(f'{SHORT[j]} ({UNITS[j]})')
        a.set_yticks(range(8),METHODS if j in (0,3) else ['']*8)
        a.set_ylim(7.55,-.55)
        a.set_xticks([np.arange(7)*.1,np.arange(6)*.2,np.arange(5)*50,
                       np.arange(4)*200,np.arange(5)*.1][j])
        a.set_xlim(0,[.68,1.10,229,770,.445][j])
        a.grid(axis='x')
        frame(a,2.6)
    save(fig,4)

def ablation():
    df=read('Figure5')
    diff=np.empty((len(GROUPS),len(TARGETS),len(SEEDS)))
    for i,g in enumerate(GROUPS):
        for j,t in enumerate(TARGETS):
            rows=df[(df.removed_group==g)&(df.target==t)].sort_values('seed')
            assert rows.seed.tolist()==SEEDS
            diff[i,j,:]=100*(rows.mae_ablated-rows.mae_full)/rows.mae_full.mean()
    avg=diff.mean(axis=-1)
    consistent=(diff>0).all(axis=-1)|(diff<0).all(axis=-1)
    assert consistent.sum()==3
    fig=plt.figure(figsize=(7.2,5.84))
    a=fig.add_axes([.222,.402,.68,.535])
    cbax=fig.add_axes([.919,.448,.016,.44])
    im=a.imshow(avg,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-20,vcenter=0,vmax=20),
                aspect='auto',interpolation='nearest')
    a.set_yticks(range(9),NAMES,fontsize=8.1)
    a.set_xticks(range(5),SHORT,fontsize=8.6)
    a.set_title('(a) Change in MAE after group removal (%)',loc='left',pad=6)
    for (i,j),v in np.ndenumerate(avg):
        marker=' *' if consistent[i,j] else ''
        a.text(j,i,f'{v:+.1f}{marker}',ha='center',va='center',fontsize=8.4,
               color='white' if abs(v)>13 else DARK)
    frame(a,2.5)
    cb=fig.colorbar(im,cax=cbax,ticks=range(-20,21,5),label='Relative change (%)')
    colorbar_ticks(cb)
    pairs=[(3,0),(0,4),(2,2),(1,3)]
    for k,(i,j) in enumerate(pairs):
        a=fig.add_axes([.081+.236*k,.081,.19,.196])
        v=diff[i,j]
        a.axhline(0,c='#64696b',lw=.63)
        a.plot(range(5),v,color=TEAL,alpha=.38,lw=.82)
        a.scatter(range(5),v,color=TEAL,s=17,zorder=3)
        a.axhline(v.mean(),color='#C14343',lw=1,ls='--')
        a.set_xticks(range(5),SEEDS)
        a.set_xlabel('Seed')
        if k==0:
            a.set_ylabel('MAE change (%)')
        a.set_title(f'({chr(98+k)}) {NAMES[i]}\n{SHORT[j]}',loc='center',
                    fontsize=8.1,linespacing=1.22,pad=5)
        a.set_xlim(-.31,4.31)
        a.set_yticks([[0,3,6,9,12],[0,5,10,15],[-15,-10,-5,0],[0,10,20,30]][k])
        a.set_ylim([(-.9,13.6),(-1.1,20),(-20,1.3),(-5.2,38)][k])
        a.grid(axis='y')
        frame(a,2.6)
    save(fig,5)

if __name__=='__main__':
    responses()
    cumulative()
    predictions()
    ablation()
