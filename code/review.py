"""Reproduce ENB2012 comparisons; fixed configurations."""
from pathlib import Path
import sys, os
ROOT = Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import json, hashlib, platform, warnings, itertools
import numpy as np
import pandas as pd
import scipy, sklearn, xgboost, shap, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits


from sklearn.model_selection import LeaveOneGroupOut
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import spearmanr, rankdata
R=ROOT.parent/'records'
def read(name):
    return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
def save(df,name):
    df.to_csv(R/(name+'.csv'),index=False,lineterminator='\n')
d=pd.read_excel(sys.argv[1])
cols = [f'X{i}' for i in range(1,9)]; targets=['Y1','Y2']
assert list(d.columns)==cols+targets and d.shape==(768,10)
assert not d.isna().any().any() and np.isfinite(d.to_numpy()).all()
X=d[cols]; nums=['X1','X2','X3','X4','X5','X7']; cats=['X6','X8']
names={'X1':'Relative compactness','X2':'Surface area','X3':'Wall area','X4':'Roof area','X5':'Overall height','X6':'Orientation','X7':'Glazing area','X8':'Glazing distribution','Y1':'Heating load','Y2':'Cooling load'}
groups=pd.factorize(pd.MultiIndex.from_frame(X[['X1','X2','X3','X4','X5']]))[0]

# Fixed pipeline factory copied verbatim from run_analysis.py
def make_models():
    estimators={'Linear':LinearRegression(),'Ridge':Ridge(alpha=1.0),'RandomForest':RandomForestRegressor(n_estimators=500,max_depth=None,max_features=1.0,min_samples_leaf=1,random_state=2026,n_jobs=1),'XGBoost':xgboost.XGBRegressor(n_estimators=600,max_depth=3,learning_rate=.05,subsample=1.0,colsample_bytree=1.0,reg_lambda=1.0,objective='reg:squarederror',tree_method='hist',random_state=2026,n_jobs=1),'SVR':SVR(kernel='rbf',C=100.0,gamma='scale',epsilon=.1),'MLP':MLPRegressor(hidden_layer_sizes=(100,50),activation='relu',solver='lbfgs',alpha=.001,max_iter=3000,max_fun=100000,tol=1e-6,random_state=2026)}
    result={}
    for name,est in estimators.items():
        pre=ColumnTransformer([('numeric','passthrough' if name in ['RandomForest','XGBoost'] else StandardScaler(),nums),('categorical',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),cats)],remainder='drop',sparse_threshold=0)
        if name=='MLP': est=TransformedTargetRegressor(regressor=est,transformer=StandardScaler())
        result[name]=Pipeline([('preprocess',pre),('model',est)])
    return result
def scores(y,p): return {'RMSE':float(np.sqrt(mean_squared_error(y,p))),'MAE':float(mean_absolute_error(y,p)),'R2':float(r2_score(y,p))}
models=list(make_models())
B=read('split_indices_protocolB').sort_values('row_index')
assert np.array_equal(groups+1,B.geometry_group)
geom=d.assign(geometry_group=groups+1,fold=B.fold.to_numpy()).groupby('geometry_group')
assert len(geom)==12 and geom.size().eq(64).all() and geom[cols[:5]+['fold']].nunique().eq(1).all().all()
save(geom[['fold']+cols[:5]].first().join(geom[targets].mean().add_suffix('_mean')).reset_index(),'geometry_summary')
pred=read('oof_predictions')
base=pred.query("protocol=='B'").merge(B,on=['row_index','fold'],validate='many_to_one')
summary=read('summary_metrics').set_index(['protocol','target','model'])
errors=[]
for (t,g,f),part in base.groupby(['target','geometry_group','fold']):
    assert len(part)==64 and np.array_equal(part.y_true,d[t].iloc[part.row_index])
    for m in models:
        z=scores(part.y_true,part['y_pred_'+m])
        errors.append([t,g,f,m,z['RMSE'],z['MAE']])
err=pd.DataFrame(errors,columns=['target','geometry_group','fold','model','RMSE','MAE'])
for t,g,m,v in [('Y1',6,'MLP',39.70),('Y2',6,'MLP',47.89),('Y1',7,'XGBoost',.53)]:
    assert round(err.set_index(['target','geometry_group','model']).loc[t,g,m].RMSE,2)==v
for t,m,v in [('Y1','Ridge',4.3194),('Y2','Ridge',4.7771),('Y1','MLP',13.3477),('Y2','MLP',15.7412)]:
    q=base[base.target==t]
    a=scores(q.y_true,q['y_pred_'+m])['RMSE']
    assert round(a,4)==v and abs(a-summary.loc['B',t,m].pooled_RMSE)<1e-12
save(err,'geometry_rmse_protocolB')

def fit(m,t,tr,te,extended=False):
    pipe=make_models()[m]
    if extended:
        pipe.set_params(model__regressor__max_iter=20000,model__regressor__max_fun=200000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pipe.fit(X.iloc[tr],d[t].iloc[tr])
        yhat=pipe.predict(X.iloc[te])
    warn=' | '.join(str(w.message).splitlines()[0] for w in caught if issubclass(w.category,ConvergenceWarning))
    return pipe,yhat,warn

splits=list(LeaveOneGroupOut().split(X,groups=groups))
C=B.copy()
metrics=[]
rows=[]
orig={}
thread_limit=threadpool_limits(limits=1)
for f,(tr,te) in enumerate(splits,1):
    assert len(te)==64 and len(tr)==704 and np.all(groups[te]==f-1)
    C.loc[te,'fold']=f
    for t in targets:
        part=pd.DataFrame(dict(protocol='C',row_index=te,fold=f,target=t,y_true=d[t].iloc[te]))
        for m in models:
            pipe,yhat,warn=fit(m,t,tr,te)
            part['y_pred_'+m]=yhat
            z=scores(part.y_true,yhat)
            metrics.append(dict(protocol='C',target=t,model=m,fold=f,geometry_group=f,**z))
            if m=='MLP':
                orig['C',t,f]=(pipe['model'].regressor_.n_iter_,warn,z['RMSE'])
        rows.append(part)
    print('LOGO',f,flush=True)
save(C,'split_indices_protocolC')
F=pd.DataFrame(metrics)
save(F,'fold_metrics_protocolC')
P=pd.concat(rows).sort_values(['row_index','target'])
P['y_pred_XGBoost']=P.y_pred_XGBoost.astype('float64')  # lossless float32 export
save(P,'oof_predictions_protocolC')
assert len(F)==144 and len(P)==1536 and not P.duplicated(['row_index','target']).any()
def aggregate(df,keys,fields):
    a=df.groupby(keys)[fields].agg(['mean','std'])
    a.columns=['_'.join(x) for x in a.columns]
    return a.reset_index()
S=aggregate(F,['protocol','target','model'],['RMSE','MAE','R2'])
for i,r in S.iterrows():
    q=P[P.target==r.target]
    for k,v in scores(q.y_true,q['y_pred_'+r.model]).items():
        S.loc[i,'pooled_'+k]=v
save(S,'summary_metrics_protocolC')
save(err.drop(columns='MAE').merge(F.drop(columns=['MAE','R2','protocol']),on=['target','model','geometry_group'],suffixes=('_B','_C'),validate='one_to_one'),'geometry_rmse_B_vs_C')
old=read('fold_metrics').query("model=='MLP'").set_index(['protocol','target','fold'])
# The archived run log contains the original evaluation warning list.
raw=(R/'run_log.txt').read_text('utf8').split('\n',1)[1]
_,end=json.JSONDecoder().raw_decode(raw)
warnings_ab,_=json.JSONDecoder().raw_decode(raw[end:].lstrip())
for a in json.loads((R/'fit_details.json').read_text()):
    if a['model']=='MLP':
        key=({'random5':'A','geometry5':'B'}[a['scheme']],a['target'],a['fold'])
        orig[key]=(a['n_iter'],'Iteration limit' if any(all(w[k]==a[k] for k in ['scheme','target','model','fold']) and w['category']=='ConvergenceWarning' for w in warnings_ab) else '',old.loc[key].RMSE)
sens=[]
for (p,t,f),(n,w,e) in sorted(orig.items()):
    folds=read('split_indices_protocol'+p).sort_values('row_index').fold.to_numpy()
    tr,te=np.where(folds!=f)[0],np.where(folds==f)[0]
    pipe,yhat,msg=fit('MLP',t,tr,te,True)
    new=scores(d[t].iloc[te],yhat)['RMSE']
    sens.append([p,t,f,n,pipe['model'].regressor_.n_iter_,bool(w),bool(msg),e,new,new-e,w,msg])
    print(p,t,f,flush=True)
D=pd.DataFrame(sens,columns='protocol target fold n_iter_original n_iter_extended warning_original warning_extended RMSE_original RMSE_extended delta_extended_minus_original message_original message_extended'.split())
save(D,'mlp_convergence_sensitivity')
save(aggregate(D,['protocol','target'],['RMSE_original','RMSE_extended']),'mlp_convergence_summary')


# Matched held-out sample, using exactly the recorded Protocol A splits.
selection=json.loads((R/'mlp_shap_selection.json').read_text())
a=read('split_indices_protocolA').sort_values('row_index').fold.to_numpy()
full=read('shap_mean_abs').query("model=='XGBoost'")
matched=[]
for t in targets:
    values=[]
    for entry in selection:
        if entry['target']!=t: continue
        f=entry['fold']
        tr=np.where(a!=f)[0]
        te=np.array(entry['explained_rows'])
        assert len(np.unique(te))==20 and (a[te]==f).all()
        pipe,yhat,_=fit('XGBoost',t,tr,te)
        ref=pred[(pred.target==t)&(pred.protocol=='A')].set_index('row_index')
        np.testing.assert_allclose(yhat,ref.loc[te,'y_pred_XGBoost'],rtol=0,atol=1e-12)
        pre=pipe['preprocess']
        ex=shap.TreeExplainer(pipe['model'],feature_perturbation='tree_path_dependent',model_output='raw')
        phi=ex.shap_values(pre.transform(X.iloc[te]),check_additivity=True)
        sums=np.zeros((20,8))
        for j,name in enumerate(pre.get_feature_names_out()):
            sums[:,cols.index(name.split('__')[1].split('_')[0])]+=phi[:,j]
        values.extend(sums)
    assert len(values)==100
    imp=np.abs(values).mean(axis=0)
    ref=full[full.target==t].set_index('feature').loc[cols]
    rho=spearmanr(ref.mean_abs_SHAP,imp).statistic
    for i,x in enumerate(cols):
        matched.append([t,x,ref.loc[x,'mean_abs_SHAP'],imp[i],rankdata(-ref.mean_abs_SHAP)[i],rankdata(-imp)[i],rho])
save(pd.DataFrame(matched,columns='target feature mean_abs_SHAP_768 mean_abs_SHAP_100 rank_768 rank_100 spearman'.split()),'shap_xgb_same100')
