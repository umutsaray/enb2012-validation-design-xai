from pathlib import Path
ROOT=Path(__file__).resolve().parent
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'analysis_outputs'; FIG=ROOT/'figures'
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
