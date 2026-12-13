"""Verify the archived CSV bytes and recalculate scores from held-out predictions."""
from pathlib import Path
import hashlib, subprocess, sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

base=Path(__file__).resolve().parent.parent
def load(n):
    return pd.read_csv(base/'records'/(n+'.csv'),float_precision='round_trip')
def table(d,fmt='.4f'):
    return d.to_markdown(index=False,floatfmt=fmt)
def digest(b):
    return hashlib.sha256(b).hexdigest()
def git(*args):
    return subprocess.check_output(['git',*args],cwd=base)
hashes=[]
for path in git('ls-tree','-r','--name-only','v1.0.0','records').decode().splitlines():
    if path.endswith('.csv'):
        a=digest(git('show','v1.0.0:'+path))
        b=digest((base/path).read_bytes())
        assert a==b,path
        hashes.append([Path(path).name,a,b])
assert len(hashes)==7
sections=['# ENB2012 | Verification and supplementary analyses','## Archived records · SHA-256',table(pd.DataFrame(hashes,columns=['File','v1.0.0','Current'])),
'Python '+sys.version.split()[0]+' · Single thread · model seed 2026 · shuffled split seed 42 · matched sample seed 31415 + fold.']
err=load('geometry_rmse_protocolB')
geo=load('geometry_summary')
comp=load('geometry_rmse_B_vs_C')
C=load('fold_metrics_protocolC')
S=load('summary_metrics_protocolC')
assert len(comp)==len(err)==len(C)==144
scores=['RMSE','MAE','R2']
def calculate(q,m):
    return [fn(q.y_true,q['y_pred_'+m]) for fn in (root_mean_squared_error,mean_absolute_error,r2_score)]
checks=[]
for t,g,m,v in [('Y1',6,'MLP',39.70),('Y2',6,'MLP',47.89),('Y1',7,'XGBoost',0.53)]:
    val=err.set_index(['target','geometry_group','model']).loc[t,g,m].RMSE
    assert round(val,2)==v
    checks.append([t+' G'+str(g)+' '+m,f'{v:.2f}',f'{val:.2f}','PASS'])
for protocol in ['B','C']:
    split=load('split_indices_protocol'+protocol)
    assert len(split)==split.row_index.nunique()==768
    assert split.groupby('geometry_group').fold.nunique().eq(1).all()
    a=(load('oof_predictions').query("protocol=='B'") if protocol=='B' else load('oof_predictions_protocolC')).merge(split,on=['row_index','fold'])
    assert len(a)==1536 and a.groupby(['target','geometry_group']).size().eq(64).all()
    for (t,g),q in a.groupby(['target','geometry_group']):
        for m in C.model.unique():
            row=comp.set_index(['target','geometry_group','model']).loc[t,g,m]
            values=calculate(q,m)
            np.testing.assert_allclose(values[0],row['RMSE_'+protocol],atol=1e-10,rtol=0)
            if protocol=='C':
                ref=C.set_index(['target','geometry_group','model']).loc[t,g,m]
                np.testing.assert_allclose(values,ref[scores].astype(float),atol=1e-10,rtol=0)
    if protocol=='B':
        for t,m,v in [('Y1','Ridge',4.3194),('Y2','Ridge',4.7771),('Y1','MLP',13.3477),('Y2','MLP',15.7412)]:
            val=calculate(a[a.target==t],m)[0]
            ref=load('summary_metrics').set_index(['protocol','target','model']).loc['B',t,m].pooled_RMSE
            assert abs(val-ref)<1e-12 and round(val,4)==v
            checks.append([t+' pooled '+m,f'{v:.4f}',f'{val:.4f}','PASS'])
    else:
        for _,r in S.iterrows():
            np.testing.assert_allclose(calculate(a[a.target==r.target],r.model),[r['pooled_'+k] for k in scores],atol=1e-10,rtol=0)
sections+=['## 1 · Protocol B',pd.DataFrame(checks,columns=['RMSE','Expected','Observed','Status']).to_markdown(index=False,disable_numparse=True),table(geo)]
for metric in ['RMSE','MAE']:
    sections+=[metric,table(err.pivot(index=['target','geometry_group','fold'],columns='model',values=metric).reset_index())]
def paired(frame,fields):
    for k in fields:
        frame[k]=[f'{u:.4f} ± {v:.4f}' for u,v in zip(frame.pop(k+'_mean'),frame.pop(k+'_std'))]
    return table(frame)
sections+=['## 2 · Protocol C | LOGO','12 folds · 704 training rows · 64 test rows · unweighted mean ± sample SD',paired(S,scores)]
for t in ['Y1','Y2']:
    q=comp[comp.target==t].copy()
    q['B / C']=[f'{x:.4f} / {y:.4f}' for x,y in zip(q.RMSE_B,q.RMSE_C)]
    sections+=[t+' · RMSE B / C',table(q.pivot(index='geometry_group',columns='model',values='B / C').reset_index())]
D=load('mlp_convergence_sensitivity')
assert len(D)==44 and not D.duplicated(['protocol','target','fold']).any()
assert (D.n_iter_extended<=20000).all()
assert (D.warning_extended==D.message_extended.notna()).all()
for p,df in [('A',load('fold_metrics')),('B',load('fold_metrics')),('C',C)]:
    ix=['target','fold']
    ref=df[(df.protocol==p)&(df.model=='MLP')].set_index(ix).RMSE.sort_index()
    np.testing.assert_allclose(ref,D[D.protocol==p].set_index(ix).RMSE_original.sort_index(),atol=1e-12)
sections+=['## 3 · MLP convergence sensitivity','Original 3000 / 100000 · Extended 20000 / 200000 (max_iter / max_fun). Differences are extended minus original.',paired(load('mlp_convergence_summary'),['RMSE_original','RMSE_extended'])]
for k in ['original','extended']:
    q=D[D['warning_'+k]]
    sections+=[f'{k} convergence warnings · {len(q)} of {len(D)} fits']
    if len(q): sections.append(table(q.iloc[:,:10]))
h=load('shap_xgb_same100')
assert len(h)==16
sections+=['## 4 · Matched TreeSHAP','20 held-out rows per fold · average ranks for ties · Spearman across eight features',table(h)]
(base/'VERIFICATION_REPORT_v1.1.md').write_text('\n\n'.join(sections)+'\n',encoding='utf8')
print('PASS',len(hashes),len(checks),len(C),len(D),len(h))
