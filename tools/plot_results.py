"""Plot summary CSVs, excluding incomplete groups. Not an exact typesetting clone."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
L96=['none','fixed_fixed','fixedsite_d','catalog_a_ind','catalog_a_joint','catalog_d']
SHQG=['point_only','fixed_threshold','fixedsite_d','catalog_a_ind','catalog_d']
LABELS={'none':'Numerical only','point_only':'Numerical only','fixed_fixed':'Fixed targets, fixed thresholds','fixed_threshold':'Fixed targets, fixed thresholds','fixedsite_d':'Fixed targets, adaptive thresholds','catalog_a_ind':'AQD-A-ind','catalog_a_joint':'AQD-A-joint','catalog_d':'AQD-D','a_ind':'AQD-A-ind','independent_a_joint':'AQD-A-joint (ind.)','a_joint':'AQD-A-joint (dep.)','independent_d':'AQD-D (ind.)','d':'AQD-D (dep.)'}
def complete(d,expected):
    if 'eligible' in d:return d[d.eligible.eq(1)].copy()
    if 'completed' in d:return d[d.completed.eq(d.expected)].copy()
    if 'n_completed' in d:return d[d.n_completed.eq(expected)].copy()
    raise ValueError('No completion counts')
def line(ax,d,x,y,methods,lo=None,hi=None):
    for m in methods:
        q=d[d.method.eq(m)].sort_values(x)
        if q.empty:continue
        xs=q[x].to_numpy(float);ys=q[y].to_numpy(float)
        i=methods.index(m)
        p,=ax.plot(xs,ys,marker=['o','s','^','D','v','X'][i],markersize=5,
                   linewidth=1.6,linestyle=['--',':','-.','-','--','-'][i],
                   color=['#53585d','#c37f00','#0072b2','#009c76','#b95094','#d34c00'][i],
                   markerfacecolor='white' if i in (2,3) else None,label=LABELS.get(m,m))
        if lo and hi and lo in q and hi in q:
            ax.fill_between(xs,q[lo].to_numpy(float),q[hi].to_numpy(float),color=p.get_color(),alpha=.13)
    ax.set_xticks(sorted(d[x].unique()))
    ax.grid(alpha=.2)
def finish(fig,axs,out):
    h,l=next(((a.get_legend_handles_labels()) for a in axs if a.get_legend_handles_labels()[0]),([],[]))
    if h:fig.legend(h,l,ncol=3,loc='upper center',frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,0,1,.86));out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,bbox_inches='tight');plt.close(fig)
def plot(kind,d,out):
    if kind=='l96-inflation':
        d['ci95_low']=d.ci95_low.clip(lower=0)
        d=d[d.inflation_kind.eq('mult')];fig,axs=plt.subplots(2,2,figsize=(10,7))
        for i,loc in enumerate(['global','local']):
            q=d[d.localization.eq(loc)];line(axs[0,i],q,'inflation','rmse_mean',L96,'ci95_low','ci95_high');line(axs[1,i],q,'inflation','spread_rmse',L96);axs[1,i].axhline(1,ls=':',c='grey');axs[0,i].set_title(loc);axs[1,i].set_xlabel('Inflation');axs[0,i].set_ylabel('RMSE');axs[1,i].set_ylabel('Spread / RMSE')
        inset=axs[0,0].inset_axes([.35,.38,.60,.57])
        zoom=d[(d.localization=='global') & (d.inflation>=1.010)]
        line(inset,zoom,'inflation','rmse_mean',L96,'ci95_low','ci95_high')
        inset.tick_params(labelsize=6)
        inset.set_xticks([1.01,1.02,1.03])
    elif kind=='shqg-inflation':
        fig,axs=plt.subplots(2,3,figsize=(12,7));d['ratio']=d.analysis_spread_mean/d.analysis_rmse_mean
        for i,k in enumerate([20,50,100]):
            q=d[d.nmember.eq(k)];line(axs[0,i],q,'inflation','analysis_rmse_mean',SHQG);line(axs[1,i],q,'inflation','ratio',SHQG);axs[0,i].set_title(f'K = {k}');axs[1,i].set_xlabel('Inflation');axs[0,i].set_yscale('log');axs[1,i].set_yscale('log');axs[1,i].axhline(1,ls=':',c='grey');axs[0,i].set_ylabel('RMSE');axs[1,i].set_ylabel('Spread / RMSE')
            best=q.groupby('inflation').analysis_rmse_mean.mean().idxmin()
            for ax in axs[:,i]:ax.axvline(best,ls='--',color='gray',lw=1)
    elif kind in ('shqg-budget','shqg-noise','shqg-ensemble'):
        fig,axs=plt.subplots(1,1,figsize=(7,4.8))
        if kind=='shqg-ensemble':
            line(axs,d,'nmember','analysis_rmse_mean',SHQG)
            axs.set_xticks([20,50,100],['20 (1.020)','50 (1.010)','100 (1.005)'])
            axs.set_xlabel('Ensemble size (inflation)')
        else:
            line(axs,d,'x','analysis_rmse_mean',SHQG)
            axs.set_xlabel('Binary query budget' if kind=='shqg-budget' else 'Binary noise SD (m/s)')
        axs.set_ylabel('RMSE (m/s)')
    elif kind=='l96-dependent':
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,c in zip(axs,[50,70]):
            q=d[d.coverage.eq(c)];line(ax,q,'rho','rmse_mean',['a_ind','independent_a_joint','a_joint','independent_d','d'],'ci95_low','ci95_high');ax.set_title(f'Coverage {c}%');ax.set_xlabel('Latent correlation');ax.set_ylabel('RMSE')
    else:
        is_l=kind=='l96-main';key='localization' if is_l else 'mode'
        if key not in d:d[key]='global'
        modes=[m for m in ['global','local'] if m in d[key].values]
        fig,axs=plt.subplots(1,len(modes),figsize=(5*len(modes),4),squeeze=False)
        for ax,m in zip(axs.ravel(),modes):
            q=d[d[key].eq(m)];line(ax,q,'coverage','rmse_mean' if is_l else 'analysis_rmse_mean',L96 if is_l else SHQG,'ci95_low' if is_l else 'rmse_ci95_low','ci95_high' if is_l else 'rmse_ci95_high');ax.set_title('Localized (rounded means only)' if m=='local' and 'source' in q else ('Localized' if m=='local' else 'Nonlocalized'));ax.set_xlabel('Numerical observation coverage (%)');ax.set_ylabel('RMSE' if is_l else 'RMSE (m/s)')
    finish(fig,np.asarray(axs).ravel(),out)
