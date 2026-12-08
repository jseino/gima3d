"""Regenerate publication Figures 2–5 and table exports from archived records.

Adapted from provenance/historical/analysis/build_figures_tables.py by making paths explicit,
placing execution under a function, and omitting the superseded workflow figure.
The numerical calculations and appearance of Figures 2–5 are retained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_figures_tables(output_dir, repository_root, reference):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    from gima3d.reanalysis import _repository_root, _load_reference_reproducer

    root = _repository_root(repository_root)
    B = Path(output_dir).resolve()
    B.mkdir(parents=True, exist_ok=True)
    F = B / "figures"
    F.mkdir(exist_ok=True)
    S = root / "provenance/historical/reference/results"
    P = S / "paper5"
    reproduce_metrics = reference.reproduce_metrics
    write_outputs = reference.write_outputs

    tau = 1e-7
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
        'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,
        'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#40464D','axes.linewidth':.6,'savefig.facecolor':'white'})

    groups = ['base_even','global','fixed_polarity','bond_polarity','graph3d','angles','polar_joint3','torsion_even_odd','gasteiger']
    names = ['Local geometry','Global shape','Fixed atomic polarity','Bond polarity','Graph-conditioned distances','Bond angles','Polar three-body','Dihedral','Gasteiger charges']
    gn = dict(zip(groups,names));gn['all']='All features'
    targets = ['mu','alpha','gap','U0','Cv']
    labels = [r'$\mu$ (D)',r'$\alpha$ (bohr$^3$)','Gap (meV)',r'$U_0^{\mathrm{corr}}$ (meV)',r'$C_V$ (cal mol$^{-1}$ K$^{-1}$)']
    methods = ['GIMA-3D','SOAP','MBTR','HDAD-adapted','MBDF','RDKit-All','RDKit-FP+2D','ViSNet']
    def display_method(method):
        """Use publication names while preserving recorded method keys and paths."""
        return {'GIMA-3D':'GIMA-3D','HDAD':'HDAD-adapted'}.get(method,method)

    colors = ['#006D77','#4F6997','#577D43','#916042','#9270A2','#BD8552','#7C858B','#C14343']
    gt = pd.read_csv(next((P/'stress').rglob('table2_figure2_nine_group_responses.csv'))).set_index('group')
    raw = pd.read_csv(next((P/'stress').rglob('descriptor_response_per_molecule.csv')))
    order = ['all']+groups
    cols = ['noise_distance_median_at_max','stretch_distance_median_at_max','bend_distance_median_at_max','torsion_amplitude_median','mirror_distance_median']
    vals = gt.loc[order,cols].to_numpy()
    frac = np.zeros_like(vals)
    for i,g in enumerate(order):
        for j,(k,l) in enumerate([('noise',.01),('stretch',.05),('bend',5.)]):
            a = raw[(raw.group==g)&(raw.kind==k)&np.isclose(raw.level,l)]
            assert len(a)==40
            frac[i,j]=(a.rms_standardized_response>tau).mean()
        frac[i,3]=gt.loc[g,'torsion_responsive_fraction']
        frac[i,4]=1-gt.loc[g,'mirror_collision_rate']

    fig,ax=plt.subplots(1,2,figsize=(8.1,4.7),gridspec_kw={'width_ratios':[1,1]},layout='constrained')
    cm=plt.get_cmap('viridis').copy();cm.set_bad('#F0F1F2')
    v=np.ma.masked_where(vals<=tau,vals)
    im=ax[0].imshow(v,norm=LogNorm(vmin=.002,vmax=.6),cmap=cm,aspect='auto')
    im2=ax[1].imshow(frac,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    for a in ax:
        a.set_xticks(range(5),['Noise','Stretch','Bend','Torsion','Mirror'],rotation=35,ha='right')
        a.set_yticks(range(10))
        a.tick_params(length=0,pad=4)
    ax[0].set_yticklabels([gn[x] for x in order]);ax[1].set_yticklabels([])
    ax[0].set_title('(a) Median standardized RMS',loc='left',fontweight='bold')
    ax[1].set_title('(b) Responsive molecules (%)',loc='left',fontweight='bold')
    for i in range(10):
        for j in range(5):
            value=vals[i,j]
            t=r'$\leq\tau$' if value<=tau else f'{value:.3f}'
            ax[0].text(j,i,t,ha='center',va='center',fontsize=7,color='white' if tau<value<.09 else '#252B30')
            ax[1].text(j,i,f'{100*frac[i,j]:.0f}' if frac[i,j] in (0,1) else f'{100*frac[i,j]:.1f}',ha='center',va='center',fontsize=7.5,color='white' if frac[i,j]>.55 else '#252B30')
    cb=fig.colorbar(im,ax=ax[0],orientation='horizontal',pad=.03,shrink=.84);cb.ax.tick_params(labelsize=7)
    cb2=fig.colorbar(im2,ax=ax[1],orientation='horizontal',pad=.03,shrink=.84,ticks=[0,.5,1]);cb2.ax.set_xticklabels(['0','50','100']);cb2.ax.tick_params(labelsize=7)
    fig.savefig(F/'group_response.pdf',bbox_inches='tight');plt.close(fig)

    comparison={}
    for m in ['GIMA-3D','SOAP','MBTR','HDAD','MBDF','RDKit-All','RDKit-FP+2D']:
        source_method = reference.historical_method_name if m == 'GIMA-3D' else m
        comparison[m]=pd.read_csv(S/'stress'/source_method/'figure3_table.csv')
    fig,axs=plt.subplots(2,3,figsize=(8.2,4.8),layout='constrained')
    for a,m,col in zip(axs.flat,['GIMA-3D','MBTR','HDAD','MBDF','RDKit-All','SOAP'],[colors[0],colors[2],colors[3],colors[4],colors[5],colors[1]]):
        t=comparison[m].copy()
        # Keep every distinct cumulative stage, including GIMA-3D's Gasteiger step.
        t=t.drop_duplicates(subset=['n_columns','torsion_amplitude_median'])
        a.plot(t.n_columns,t.torsion_amplitude_median,'o-',color=col,lw=1.5,ms=4)
        a.set_title(display_method(m),loc='left',fontweight='bold')
        a.set_xlabel('Retained features')
        a.set_ylabel('Median torsion amplitude')
        a.set_ylim(bottom=0)
        a.grid(axis='y',alpha=.18)
        if len(t)==1:
            a.set_xlim(t.n_columns.iloc[0]-.1*t.n_columns.iloc[0],t.n_columns.iloc[0]+.1*t.n_columns.iloc[0])
            a.set_xticks(t.n_columns)
        if m=='GIMA-3D':
            dihedral=t.loc[t.stage=='S8_torsion_even_odd'].iloc[0]
            a.annotate('+ Dihedral',xy=(dihedral.n_columns,dihedral.torsion_amplitude_median),xytext=(.40,.75),textcoords='axes fraction',fontsize=7,arrowprops={'arrowstyle':'->','lw':.7})
    fig.savefig(F/'cumulative_response.pdf',bbox_inches='tight');plt.close(fig)

    # Recompute GIMA metrics from saved per-seed predictions, aggregate the six
    # comparators' execution records, and read the hash-verified ViSNet CSVs.
    seed_metrics,metric_summary,record_audit=reproduce_metrics()
    write_outputs(seed_metrics,metric_summary,record_audit)
    metric_index=metric_summary.set_index(['method','family','target'])
    def prediction_row(method,target,family='residual_block'):
        return metric_index.loc[(method,'ViSNet' if method=='ViSNet' else family,target)]
    means=np.array([[prediction_row(m,t)['mae_mean'] for t in targets] for m in methods])
    sds=np.array([[prediction_row(m,t)['mae_sd'] for t in targets] for m in methods])
    fig,axs=plt.subplots(2,3,figsize=(8.2,6.3),layout='constrained')
    for j,a in enumerate(axs.flat):
        if j==5:
            a.axis('off')
            a.text(.05,.65,'Fixed-length representations',fontsize=10,fontweight='bold',transform=a.transAxes)
            a.text(.05,.48,'Mean test MAE ± sample SD\nFive training seeds',fontsize=9,linespacing=1.6,transform=a.transAxes)
            a.text(.05,.20,'ViSNet: one seed (42)',fontsize=9,color=colors[-1],transform=a.transAxes)
            continue
        for i in range(8):
            a.errorbar(means[i,j],i,xerr=sds[i,j] if i<7 else None,fmt='D' if i==7 else 'o',color=colors[i],ms=4,elinewidth=1,capsize=2)
        a.set_xlabel(labels[j]);a.grid(axis='x',alpha=.18);a.set_xlim(left=0)
        a.set_yticks(range(8),[display_method(m) for m in methods] if j in (0,3) else []);a.tick_params(axis='y',length=0)
        a.set_title(f'({chr(97+j)})',loc='left',fontweight='bold')
        a.invert_yaxis()
    fig.savefig(F/'property_mae.pdf',bbox_inches='tight');plt.close(fig)

    delta=np.zeros((9,5));delta_sd=delta.copy();relative=delta.copy();consistent=np.zeros((9,5),bool)
    seed_deltas={}
    for j,t in enumerate(targets):
        data=json.loads((P/f'targets/{t}/ablation/summary.json').read_text())
        for row in data['ablations']:
            g=row['removed_group'];i=groups.index(g)
            v=np.array([x[0]['delta_mae'] for x in row['paired_seed_deltas']])
            delta[i,j]=v.mean();delta_sd[i,j]=v.std(ddof=1);relative[i,j]=100*v.mean()/means[0,j]
            consistent[i,j]=np.all(v>0) or np.all(v<0)
            seed_deltas[(g,t)]=100*v/means[0,j]
    assert consistent.sum()==3
    fig=plt.figure(figsize=(8.2,6.9),layout='constrained')
    gs=fig.add_gridspec(2,4,height_ratios=[2.2,1])
    a=fig.add_subplot(gs[0,:]);im=a.imshow(relative,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-20,vcenter=0,vmax=20),aspect='auto')
    a.set_yticks(range(9),names);a.set_xticks(range(5),[r'$\mu$',r'$\alpha$','Gap',r'$U_0^{\mathrm{corr}}$',r'$C_V$'])
    a.tick_params(length=0);a.set_title('(a) Change in MAE after group removal (%)',loc='left',fontweight='bold')
    for i in range(9):
        for j in range(5):
            st=' *' if consistent[i,j] else ''
            a.text(j,i,f'{relative[i,j]:+.1f}{st}',ha='center',va='center',fontsize=8,color='white' if abs(relative[i,j])>13 else '#252B30')
    fig.colorbar(im,ax=a,pad=.02,shrink=.85,label='Relative change (%)')
    selected=[('bond_polarity','mu','Bond polarity / '+r'$\mu$'),('base_even','Cv','Local geometry / '+r'$C_V$'),('fixed_polarity','gap','Fixed polarity / Gap'),('global','U0','Global shape / '+r'$U_0^{\mathrm{corr}}$')]
    for k,(g,t,title) in enumerate(selected):
        a=fig.add_subplot(gs[1,k]);v=seed_deltas[g,t]
        a.axhline(0,c='#62686D',lw=.7);a.scatter(range(5),v,color=colors[0],s=22,zorder=3)
        a.plot(range(5),v,color=colors[0],alpha=.3,lw=.8)
        a.axhline(v.mean(),color='#C14343',lw=1,ls='--')
        a.set_xticks(range(5),[11,22,33,42,55]);a.set_xlabel('Seed');a.set_title(title,fontsize=8.5)
        a.set_ylabel('MAE change (%)' if k==0 else '')
        a.grid(axis='y',alpha=.15)
        if k==0:
            a.text(-.42,1.04,'(b)',transform=a.transAxes,fontsize=10,fontweight='bold',ha='left',va='bottom').set_in_layout(False)
    fig.savefig(F/'ablation.pdf',bbox_inches='tight');plt.close(fig)

    # Figure 1 is maintained separately as an editable PowerPoint drawing.

    def esc(s):
        return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
    def pm(m,s,k=4,bold=False):
        z=f'{m:.{k}f} \\pm {s:.{k}f}'
        return ('{\\boldmath$'+z+'$}') if bold else '$'+z+'$'
    def table(path,caption,label,heads,rows,spec=None,notes=''):
        n=len(heads);spec=spec or ('l'+'r'*(n-1))
        t=['\\begin{table}[htbp]','\\centering','\\caption{'+caption+'}','\\label{'+label+'}',r'\fontsize{8.2}{11.2}\selectfont',r'\setlength{\tabcolsep}{4pt}',r'\renewcommand{\arraystretch}{1.25}',r'\begin{tabular}{'+spec+'}',r'\toprule',' & '.join(heads)+r' \\',r'\midrule']
        for row in rows:t.append(' & '.join(row)+r' \\')
        t += [r'\bottomrule',r'\end{tabular}']
        if notes:t += [r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+notes+r'\end{minipage}']
        t += [r'\end{table}','']
        (B/path).write_text('\n'.join(t))
    def rsp(v):return r'$\leq\tau$' if v<=tau else f'{v:.4f}'
    rows=[]
    for g in order:rows.append([gn[g],f'{int(gt.loc[g,"n_columns"]):,}']+[rsp(float(gt.loc[g,c])) for c in cols])
    table('table_group_response.tex','全群と各情報群の構造応答。値は親分子間の中央値。','tab:group-response',['Information group','$D$','Noise','Stretch','Bend','Torsion','Mirror'],rows,notes=r'$D$は採用特徴数を表す。応答距離は訓練標準偏差で規格化した無次元量である。Noise: 0.01 Å; stretch: 0.05 Å; bend: 5$^\circ$. ねじれは各親分子の最大配座間距離、鏡映は元構造との距離。$\tau=10^{-7}$。')
    rows=[]
    for m in ['GIMA-3D','SOAP','MBTR','HDAD','MBDF','RDKit-All','RDKit-FP+2D']:
        d=comparison[m].iloc[-1]
        rows.append([display_method(m),str(int(d.n_columns)),rsp(d.torsion_amplitude_median),rsp(d.mirror_distance_median),str(round(d.torsion_collision_rate*37800)),str(round(d.mirror_collision_rate*250)),f'{d.nearest_distance_p01:.4f}'])
    table('table_descriptor_response.tex','完成した固定長表現の構造応答と識別。','tab:descriptor-response',['Representation','$D$','Torsion','Mirror','Tor. pairs','Mir. pairs','NN $P_1$'],rows,notes=r'$D$は採用特徴数を表す。応答距離は訓練標準偏差で規格化した無次元量である。Tor. pairsとMir. pairsは、距離が$\tau$以下となった配座対数（全37,800対）と鏡映対数（全250対）。NN $P_1$は背景1,500分子の最近傍距離の第1百分位。')
    rows=[]
    for m in methods[:7]:
        rr=[display_method(m)]
        for family in ['xgboost','residual_flat','residual_block']:
            v=prediction_row(m,'mu',family)
            best=min(prediction_row(other,'mu',family)['mae_mean'] for other in methods[:7])
            rr.append(pm(v['mae_mean'],v['mae_sd'],4,bold=v['mae_mean']==best))
        rows.append(rr)
    table('table_mu_learners.tex','双極子モーメントの大きさのテストMAE（D）。','tab:mu-learners',['Representation','XGBoost','Flat residual MLP','Block residual MLP'],rows,notes='Flat residual MLPは単一分岐型、Block residual MLPは群別分岐型を表す。同一のテスト1,000分子に対する5シードの平均 $\\pm$ 標本標準偏差。太字は各学習器における最小の平均MAE。')
    rows=[]
    for i,m in enumerate(methods):
        rr=[display_method(m)]
        for j in range(5):
            k=1 if j in (2,3) else 4
            rr.append(f'${means[i,j]:.{k}f}$' if i==7 else pm(means[i,j],sds[i,j],k,bold=i==np.argmin(means[:7,j])))
        rows.append(rr)
    heads=['Representation',r'$\mu$ (D)',r'$\alpha$ (bohr$^3$)','Gap (meV)',r'$U_0^{\mathrm{corr}}$ (meV)',r'$C_V$']
    table('table_property_mae.tex','五物性のテストMAE。','tab:property-mae',heads,rows,notes=r'固定長表現は群別分岐型残差モデルの5シード平均 $\pm$ 標本標準偏差。ViSNetはシード42の単回評価。太字は固定長表現中の最小平均MAE。$U_0^{\mathrm{corr}}$は原子参照補正後の値、$C_V$の単位はcal mol$^{-1}$ K$^{-1}$。')

    for code,metric,key in [('A1a','RMSE','rmse'),('A1b',r'$R^2$','r2')]:
        rows=[]
        for m in methods:
            row=[display_method(m)]
            for j,t in enumerate(targets):
                v=prediction_row(m,t)
                digits=1 if key=='rmse' and j in (2,3) else 4
                row.append(f"${v[key+'_mean']:.{digits}f}$" if m=='ViSNet' else pm(v[key+'_mean'],v[key+'_sd'],digits))
            rows.append(row)
        table(f'table_{code}.tex',f'五物性のテスト{metric}。',f'tab:{code}',heads if key=='rmse' else ['Representation',r'$\mu$',r'$\alpha$','Gap',r'$U_0^{\mathrm{corr}}$',r'$C_V$'],rows,notes=r'固定長表現は5シードの平均 $\pm$ 標本標準偏差、ViSNetはシード42の値。'+('単位は表\\ref{tab:property-mae}と共通。' if key=='rmse' else 'すべて無次元。'))
    rows=[]
    for i,g in enumerate(groups):
        rows.append([names[i]]+[pm(delta[i,j],delta_sd[i,j],1 if j in (2,3) else 4) for j in range(5)])
    table('table_A2.tex','一群除去モデルと全群モデルのテストMAEの対応差。','tab:A2',['Removed group']+heads[1:],rows,notes=r'各値は同一の乱数シードで対応させた除去モデル$-$全群モデルのMAE差の、5シード平均 $\pm$ 標本標準偏差。単位は表\ref{tab:property-mae}と共通。')

    return {'figures': [str(F / name) for name in ('group_response.pdf', 'cumulative_response.pdf', 'property_mae.pdf', 'ablation.pdf')], 'tables': [str(path) for path in sorted(B.glob('table_*.tex'))], 'all_seed_same_direction': int(consistent.sum()), 'gima_mae': means[0].tolist(), 'figure1': 'maintained_separately_as_editable_powerpoint'}



def build_figures_tables(output_dir, repository_root=None):
    from gima3d.reanalysis import _load_reference_reproducer
    with _load_reference_reproducer(repository_root, output_dir) as reference:
        return _build_figures_tables(output_dir, repository_root, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=None)
    args = parser.parse_args()
    result = build_figures_tables(args.output_dir, args.repository_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
