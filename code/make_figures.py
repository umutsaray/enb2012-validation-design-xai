from pathlib import Path
ROOT=Path(__file__).resolve().parent
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'analysis_outputs'; FIG=ROOT/'figures'
import sys
if "--review" not in sys.argv:
    tree=pd.read_csv(OUT/'shap_importance.csv')
    mlp=pd.read_csv(OUT/'mlp_shap_importance.csv')
    preds=pd.read_csv(OUT/'oof_predictions.csv')

    fig,axes=plt.subplots(2,2,figsize=(8,6))
    for j,t in enumerate(['Y1','Y2']):
     p=preds[(preds.target==t)&(preds.model=='MLP')&(preds.scheme=='random5')]
     axes[0,j].scatter(p.actual,p.predicted,s=8,alpha=.5,color='#276D9C'); lim=[min(p.actual.min(),p.predicted.min()),max(p.actual.max(),p.predicted.max())]; axes[0,j].plot(lim,lim,'k--',lw=1); axes[0,j].set(xlabel='Actual',ylabel='OOF predicted',title=t+' | MLP')
     axes[1,j].scatter(p.predicted,p.residual,s=8,alpha=.5,color='#276D9C'); axes[1,j].axhline(0,color='black',ls='--',lw=1); axes[1,j].set(xlabel='OOF predicted',ylabel='Actual − predicted')
    fig.tight_layout(); fig.savefig(FIG/'manuscript_diagnostics.png',dpi=600,bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(8,5.5))
    for i,(frame,label) in enumerate([(tree,'XGBoost TreeSHAP | n=768'),(mlp,'MLP KernelSHAP | n=100')]):
     for j,t in enumerate(['Y1','Y2']):
      sub=frame[frame.target==t].sort_values('mean_abs_SHAP'); axes[i,j].barh(sub.feature,sub.mean_abs_SHAP,color='#276D9C'); axes[i,j].set(title=t+' | '+label,xlabel='Mean |SHAP|')
    fig.tight_layout(); fig.savefig(FIG/'manuscript_shap.png',dpi=600,bbox_inches='tight'); plt.close(fig)

else:
    FIG.mkdir(exist_ok=True)
    import numpy as np
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter
    base=ROOT.parent
    def read(n):
        return pd.read_csv(base/'records'/(n+'.csv'))
    def finish(fig,name):
        fig.savefig(FIG/(name+'.png'),dpi=600,bbox_inches='tight')
        plt.close(fig)
    data=read('oof_predictions').merge(read('split_indices_protocolB')[['row_index','geometry_group']],on='row_index')
    teal='#126589'
    red='#c34221'
    fig,axes=plt.subplots(2,2,figsize=(8,8),layout='constrained')
    for i,t in enumerate(['Y1','Y2']):
        part=data[data.target==t]
        v=part[['y_true','y_pred_MLP']].values
        pad=np.ptp(v)*.04
        lim=[v.min()-pad,v.max()+pad]
        for j,p in enumerate('AB'):
            ax=axes[i,j]
            q=part[part.protocol==p]
            ax.plot(lim,lim,'--',color='#555555',lw=1)
            mask=(q.geometry_group==6)&(p=='B')
            for sub,c,label in [(q[~mask],teal,'Other groups'),(q[mask],red,'G6')]:
                if len(sub): ax.scatter(sub.y_true,sub.y_pred_MLP,s=10,alpha=.65,color=c,label=label,linewidths=0)
            ax.set(xlim=lim,ylim=lim,aspect='equal',xlabel='Actual',ylabel=t+'   /   MLP out-of-fold prediction')
            if j: ax.legend(loc='lower right',fontsize=8)
            if not i: ax.set_title(['Protocol A (random 5-fold)','Protocol B (geometry holdout)'][j],fontsize=11)
    finish(fig,'Figure3_mlp_oof_A_vs_B')
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,t in zip(axes,['Y1','Y2']):
        q=data[(data.target==t)&(data.protocol=='A')]
        ax.scatter(q.y_pred_MLP,q.y_true-q.y_pred_MLP,s=8,color=teal,alpha=.55)
        ax.axhline(0,ls='--',color='black',lw=1)
        ax.set(title=t,xlabel='OOF predicted',ylabel='Actual − predicted')
    finish(fig,'review_residuals')
    for protocol,name in [('B','Figure5_geometry_rmse'),('C','review_logo')]:
        a=read('geometry_rmse_B_vs_C')
        col='RMSE_'+protocol
        norm=LogNorm(a[col].min(),a[col].max())
        fig,axs=plt.subplots(1,2,figsize=(10,6),layout='constrained')
        for ax,t in zip(axs,['Y1','Y2']):
            mat=a[a.target==t].pivot(index='geometry_group',columns='model',values=col)[['Linear','Ridge','RandomForest','XGBoost','SVR','MLP']]
            image=ax.imshow(mat,norm=norm,cmap='viridis',aspect='auto')
            ax.set_xticks(range(6),['Linear','Ridge','RF','XGBoost','SVR','MLP'],fontsize=9)
            ax.set_yticks(range(12),['G'+str(g) for g in mat.index])
            ax.set_title('Protocol '+protocol+'   /   '+t)
            for (i,j),v in np.ndenumerate(mat.values):
                ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if norm(v)<.53 else 'black')
        bar=fig.colorbar(image,ax=axs,label='RMSE (log scale)',ticks=np.geomspace(norm.vmin,norm.vmax,6),format=FuncFormatter(lambda x,pos:f'{x:.2f}'))
        bar.minorticks_off()
        finish(fig,name)
    a=read('mlp_convergence_sensitivity')
    fig,axs=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for i,t in enumerate(['Y1','Y2']):
        for j,p in enumerate('ABC'):
            ax=axs[i,j]
            q=a[(a.target==t)&(a.protocol==p)]
            ax.plot(q.fold,q.RMSE_original,'o-',color=teal,label='Original',ms=6)
            ax.plot(q.fold,q.RMSE_extended,'x--',color=red,label='Extended',ms=5)
            ax.set(title='Protocol '+p+'   /   '+t,xlabel='Fold',ylabel='RMSE',xticks=q.fold)
            ax.tick_params(labelsize=8)
            if not i and not j: ax.legend(fontsize=8)
    finish(fig,'review_convergence')
