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
from scipy.stats import rankdata
from sklearn.model_selection import KFold, GroupKFold
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

OUT = ROOT / 'analysis_outputs'; OUT.mkdir(exist_ok=True)
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
src = Path(sys.argv[1])
d = pd.read_excel(src)
cols = [f'X{i}' for i in range(1,9)]; targets=['Y1','Y2']
assert list(d.columns)==cols+targets and d.shape==(768,10)
assert not d.isna().any().any() and np.isfinite(d.to_numpy()).all()
X=d[cols]; nums=['X1','X2','X3','X4','X5','X7']; cats=['X6','X8']
names={'X1':'Relative compactness','X2':'Surface area','X3':'Wall area','X4':'Roof area','X5':'Overall height','X6':'Orientation','X7':'Glazing area','X8':'Glazing distribution','Y1':'Heating load','Y2':'Cooling load'}
groups=pd.factorize(pd.MultiIndex.from_frame(X[['X1','X2','X3','X4','X5']]))[0]
versions={k:v for k,v in [('python',platform.python_version()),('numpy',np.__version__),('pandas',pd.__version__),('scipy',scipy.__version__),('scikit-learn',sklearn.__version__),('xgboost',xgboost.__version__),('shap',shap.__version__),('matplotlib',matplotlib.__version__),('seaborn',sns.__version__)]}
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
audit={'shape':list(d.shape),'missing':int(d.isna().sum().sum()),'duplicate_rows':int(d.duplicated().sum()),'duplicate_inputs':int(X.duplicated().sum()),'geometry_groups':len(np.unique(groups)),'group_sizes':pd.Series(groups).value_counts().sort_index().to_dict(),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'surface_identity_max_error':float(np.max(abs(X.X2-X.X3-2*X.X4))),'seeds':{'split':42,'model':2026,'shap_plot':2718},'versions':versions}
dump(OUT/'data_audit.json',audit)
d.describe().T.to_csv(OUT/'descriptive_statistics.csv')
d.corr().to_csv(OUT/'pearson_correlations.csv')
pd.DataFrame({'row_id':np.arange(len(d)),'excel_row':np.arange(len(d))+2,'geometry_group':groups}).to_csv(OUT/'row_groups.csv',index=False)

def make_models():
    estimators={'Linear':LinearRegression(),'Ridge':Ridge(alpha=1.0),'RandomForest':RandomForestRegressor(n_estimators=500,max_depth=None,max_features=1.0,min_samples_leaf=1,random_state=2026,n_jobs=1),'XGBoost':xgboost.XGBRegressor(n_estimators=600,max_depth=3,learning_rate=.05,subsample=1.0,colsample_bytree=1.0,reg_lambda=1.0,objective='reg:squarederror',tree_method='hist',random_state=2026,n_jobs=1),'SVR':SVR(kernel='rbf',C=100.0,gamma='scale',epsilon=.1),'MLP':MLPRegressor(hidden_layer_sizes=(100,50),activation='relu',solver='lbfgs',alpha=.001,max_iter=3000,max_fun=100000,tol=1e-6,random_state=2026)}
    result={}
    for name,est in estimators.items():
        pre=ColumnTransformer([('numeric','passthrough' if name in ['RandomForest','XGBoost'] else StandardScaler(),nums),('categorical',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),cats)],remainder='drop',sparse_threshold=0)
        if name=='MLP': est=TransformedTargetRegressor(regressor=est,transformer=StandardScaler())
        result[name]=Pipeline([('preprocess',pre),('model',est)])
    return result
dump(OUT/'all_parameters.json',{n:m.get_params(deep=True) for n,m in make_models().items()})
splits={'random5':list(KFold(5,shuffle=True,random_state=42).split(X)),'geometry5':list(GroupKFold(5).split(X,groups=groups))}
dump(OUT/'splits.json',{s:[{'fold':i+1,'train':tr.tolist(),'test':te.tolist()} for i,(tr,te) in enumerate(sp)] for s,sp in splits.items()})
metrics=[]; predictions=[]; warnlog=[]; fitted={}; fitinfo=[]
def scores(y,p): return {'RMSE':float(np.sqrt(mean_squared_error(y,p))),'MAE':float(mean_absolute_error(y,p)),'R2':float(r2_score(y,p))}
with threadpool_limits(limits=1):
    for scheme,sp in splits.items():
        for target in targets:
            for name in make_models():
                for fold,(tr,te) in enumerate(sp,1):
                    model=make_models()[name]
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        model.fit(X.iloc[tr],d[target].iloc[tr]); p=model.predict(X.iloc[te])
                    warnlog.extend([{'scheme':scheme,'target':target,'model':name,'fold':fold,'category':w.category.__name__,'message':str(w.message)} for w in caught])
                    metrics.append({'scheme':scheme,'target':target,'model':name,'fold':fold,'n_train':len(tr),'n_test':len(te),**scores(d[target].iloc[te],p)})
                    predictions.extend([{'scheme':scheme,'target':target,'model':name,'fold':fold,'row_id':int(row),'actual':float(y),'predicted':float(pred),'residual':float(y-pred)} for row,y,pred in zip(te,d[target].iloc[te],p)])
                    est=model.named_steps['model']; info={'scheme':scheme,'target':target,'model':name,'fold':fold,'n_transformed_features':model.named_steps['preprocess'].transform(X.iloc[te]).shape[1]}
                    if name=='MLP': info.update(n_iter=int(est.regressor_.n_iter_),loss=float(est.regressor_.loss_))
                    if name=='SVR': info.update(gamma_effective=float(est._gamma),support_vectors=len(est.support_))
                    fitinfo.append(info)
                    if scheme=='random5' and name in ['RandomForest','XGBoost']: fitted[target,name,fold]=model
                print(scheme,target,name,'done',flush=True)
                pd.DataFrame(metrics).to_csv(OUT/'fold_metrics.csv',index=False)
                dump(OUT/'warnings.json',warnlog)
df=pd.DataFrame(metrics); pred=pd.DataFrame(predictions)
pred.to_csv(OUT/'oof_predictions.csv',index=False); dump(OUT/'fit_details.json',fitinfo)
agg=df.groupby(['scheme','target','model'])[['RMSE','MAE','R2']].agg(['mean','std']).reset_index()
agg.columns=['_'.join(c).strip('_') for c in agg.columns]; agg.to_csv(OUT/'metrics_summary.csv',index=False)
pooled=[]
for (s,t,n),part in pred.groupby(['scheme','target','model']):
    assert len(part)==len(d) and part.row_id.nunique()==len(d)
    pooled.append({'scheme':s,'target':t,'model':n,**scores(part.actual,part.predicted)})
pd.DataFrame(pooled).to_csv(OUT/'pooled_oof_metrics.csv',index=False)

# Exact conditional signed-rank randomization including tied ranks, omitting zero differences.
tests=[]
for target in targets:
    pivot=df[(df.scheme=='random5')&(df.target==target)].pivot(index='fold',columns='model',values='RMSE')
    for a,b in itertools.combinations(pivot.columns,2):
        delta=(pivot[a]-pivot[b]).to_numpy(); nonzero=delta[delta!=0]; ranks=rankdata(abs(nonzero))
        observed=abs(float(np.sum(ranks*np.sign(nonzero))))
        dist=[abs(float(np.sum(ranks*np.array(signs)))) for signs in itertools.product([-1,1],repeat=len(nonzero))]
        p=float(np.mean(np.array(dist)>=observed-1e-12))
        wplus=float(np.sum(ranks[nonzero>0])); wminus=float(np.sum(ranks[nonzero<0]))
        tests.append({'target':target,'model_a':a,'model_b':b,'mean_RMSE_a_minus_b':float(delta.mean()),'W_min':min(wplus,wminus),'n_nonzero':len(nonzero),'p_raw':p})
test=pd.DataFrame(tests); order=np.argsort(test.p_raw.to_numpy(),kind='stable'); adjusted=np.empty(len(test)); adjusted[order]=np.minimum(1,np.maximum.accumulate(test.p_raw.to_numpy()[order]*(len(test)-np.arange(len(test))))); test['p_holm']=adjusted; test['significant_005']=adjusted<.05
test.to_csv(OUT/'wilcoxon_holm.csv',index=False)

sns.set_theme(style='whitegrid',font='DejaVu Sans',font_scale=.9)
plt.rcParams.update({'savefig.dpi':600,'figure.dpi':100})
def save(name):
    plt.savefig(FIG/f'{name}.png',dpi=600,bbox_inches='tight',facecolor='white'); plt.close()
fig,axs=plt.subplots(2,5,figsize=(12,5.5))
for ax,c in zip(axs.flat,d.columns):
    if d[c].nunique()<20:
        counts=d[c].value_counts().sort_index(); ax.bar(np.arange(len(counts)),counts.values,color='#276D9C'); ax.set_xticks(np.arange(len(counts)),[f'{v:g}' for v in counts.index],rotation=60)
    else: ax.hist(d[c],bins=20,color='#276D9C',edgecolor='white')
    ax.set_title(c+' '+names[c],fontsize=9); ax.set_ylabel('Count')
fig.tight_layout(); save('distributions')
plt.figure(figsize=(8,6.5)); sns.heatmap(d.corr(),annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='RdBu_r',square=True,annot_kws={'fontsize':8}); plt.title('Pearson correlations (category codes are descriptive)'); save('correlation_heatmap')
for scheme in splits:
    fig,axs=plt.subplots(1,2,figsize=(9,3.4))
    for ax,t in zip(axs,targets):
        part=agg[(agg.scheme==scheme)&(agg.target==t)].sort_values('RMSE_mean')
        ax.barh(part.model,part.RMSE_mean,xerr=part.RMSE_std,color='#276D9C',capsize=3); ax.invert_yaxis(); ax.set_xlabel('RMSE (fold mean ± sample SD)'); ax.set_title(names[t])
    fig.tight_layout(); save('model_comparison_'+scheme)
best={}; shaprows=[]; checks=[]
for t in targets:
    ranking=agg[(agg.scheme=='random5')&(agg.target==t)].sort_values('RMSE_mean'); winner=ranking.iloc[0].model
    tree=ranking[ranking.model.isin(['RandomForest','XGBoost'])].iloc[0].model; best[t]={'lowest_RMSE_model':winner,'explained_tree_model':tree}
    part=pred[(pred.scheme=='random5')&(pred.target==t)&(pred.model==winner)].sort_values('row_id')
    plt.figure(figsize=(5,4)); plt.scatter(part.actual,part.predicted,s=9,alpha=.55,color='#276D9C'); lim=[min(part.actual.min(),part.predicted.min()),max(part.actual.max(),part.predicted.max())]; plt.plot(lim,lim,'k--',lw=1); plt.xlabel('Actual (dataset units)'); plt.ylabel('OOF predicted (dataset units)'); plt.title(f'{names[t]} | {winner}'); save('actual_vs_predicted_'+t)
    plt.figure(figsize=(5,4)); plt.scatter(part.predicted,part.residual,s=9,alpha=.55,color='#276D9C'); plt.axhline(0,color='black',ls='--',lw=1); plt.xlabel('OOF predicted (dataset units)'); plt.ylabel('Residual: actual − predicted'); plt.title(f'{names[t]} | {winner}'); save('residuals_'+t)
    sv=np.zeros((len(d),8)); base=np.zeros(len(d))
    for fold,(tr,te) in enumerate(splits['random5'],1):
        pipeline=fitted[t,tree,fold]; pre=pipeline.named_steps['preprocess']; transformed=pre.transform(X.iloc[te]); est=pipeline.named_steps['model']
        ex=shap.TreeExplainer(est,feature_perturbation='tree_path_dependent',model_output='raw'); vals=ex.shap_values(transformed,check_additivity=True)
        fn=pre.get_feature_names_out(); summed=np.zeros((len(te),8))
        for j,f in enumerate(fn):
            orig=f.split('__')[1].split('_')[0]; summed[:,cols.index(orig)]+=vals[:,j]
        sv[te]=summed; base[te]=float(np.asarray(ex.expected_value).reshape(-1)[0])
        error=float(np.max(abs(base[te]+summed.sum(axis=1)-pipeline.predict(X.iloc[te])))); checks.append({'target':t,'fold':fold,'max_additivity_error':error}); assert error<1e-3
    pd.DataFrame(sv,columns=cols).assign(row_id=np.arange(len(d)),base_value=base).to_csv(OUT/f'oof_shap_{t}.csv',index=False)
    importance=np.abs(sv).mean(axis=0); idx=np.argsort(importance)[::-1]
    shaprows.extend([{'target':t,'model':tree,'feature':cols[j],'description':names[cols[j]],'mean_abs_SHAP':float(importance[j]),'rank':rank+1} for rank,j in enumerate(idx)])
    np.random.seed(2718); shap.summary_plot(sv,X,feature_names=cols,show=False,plot_size=(6,4.5)); plt.title(f'{names[t]} | OOF TreeSHAP | {tree}'); save('shap_beeswarm_'+t)
    plt.figure(figsize=(6,4)); plt.barh([cols[j]+' '+names[cols[j]] for j in idx[::-1]],importance[idx[::-1]],color='#276D9C'); plt.xlabel('Mean |OOF SHAP| (dataset target units)'); plt.title(f'{names[t]} | {tree}'); save('shap_importance_'+t)
    fig,axs=plt.subplots(1,3,figsize=(10,3.2))
    for ax,j in zip(axs,idx[:3]):
        ax.scatter(X.iloc[:,j],sv[:,j],s=9,alpha=.45,color='#276D9C'); ax.axhline(0,color='gray',lw=.7); ax.set_xlabel(cols[j]+' '+names[cols[j]]); ax.set_ylabel('OOF SHAP contribution')
    fig.suptitle(names[t]+' | dependence across held-out folds'); fig.tight_layout(); save('shap_dependence_'+t)
pd.DataFrame(shaprows).to_csv(OUT/'shap_importance.csv',index=False); dump(OUT/'shap_additivity_checks.json',checks); dump(OUT/'selected_models.json',best)