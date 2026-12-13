"""Supplemental OOF KernelSHAP for the lowest observed RMSE model."""
from pathlib import Path
import sys, os, json, warnings
ROOT=Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np, pandas as pd, shap, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer,TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
OUT=ROOT/'analysis_outputs'; FIG=ROOT/'figures'; cols=[f'X{i}' for i in range(1,9)]
d=pd.read_excel(Path(sys.argv[1])); X=d[cols]; splits=json.loads((OUT/'splits.json').read_text())['random5']
protocol={'method':'KernelSHAP for MLP; tree models retain TreeSHAP','sample_seed':31415,'background_rows_per_fold':20,'test_rows_per_fold':20,'total_explained_rows_per_target':100,'nsamples':254,'l1_reg':0.0,'link':'identity','scope':'Original 8 inputs; all 254 nonempty proper coalitions when all 8 vary. Finite training-only background; marginal substitution can violate geometry constraints. Supplemental design fixed after model ranking, before explanation; no hyperparameter changes.'}
(OUT/'mlp_shap_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
selection=[]; rows=[]; checks=[]
with threadpool_limits(1):
    for t in ['Y1','Y2']:
        values=[]; indices=[]
        for split in splits:
            fold=split['fold']; tr=np.array(split['train']); te=np.array(split['test']); rng=np.random.default_rng(31415+fold)
            bg=rng.choice(tr,20,replace=False); chosen=np.sort(rng.choice(te,20,replace=False))
            selection.append({'target':t,'fold':fold,'background_rows':bg.tolist(),'explained_rows':chosen.tolist()})
            pre=ColumnTransformer([('numeric',StandardScaler(),['X1','X2','X3','X4','X5','X7']),('categorical',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),['X6','X8'])],sparse_threshold=0)
            model=Pipeline([('preprocess',pre),('model',TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=(100,50),activation='relu',solver='lbfgs',alpha=.001,max_iter=3000,max_fun=100000,tol=1e-6,random_state=2026),transformer=StandardScaler()))])
            model.fit(X.iloc[tr],d[t].iloc[tr])
            def predict(a): return model.predict(pd.DataFrame(a,columns=cols))
            ex=shap.KernelExplainer(predict,X.iloc[bg].to_numpy(),link='identity')
            v=ex.shap_values(X.iloc[chosen].to_numpy(),nsamples=254,l1_reg=0.0,silent=True)
            error=float(np.max(abs(ex.expected_value+v.sum(axis=1)-model.predict(X.iloc[chosen])))); assert error<1e-7
            checks.append({'target':t,'fold':fold,'max_additivity_error':error})
            values.append(v); indices.extend(chosen.tolist()); print(t,fold,'KernelSHAP done',flush=True)
        values=np.vstack(values); display=X.iloc[indices].reset_index(drop=True); imp=abs(values).mean(axis=0); order=np.argsort(imp)[::-1]
        pd.DataFrame(values,columns=cols).assign(row_id=indices).to_csv(OUT/f'mlp_oof_shap_{t}.csv',index=False)
        rows.extend([{'target':t,'model':'MLP','feature':cols[j],'mean_abs_SHAP':float(imp[j]),'rank':i+1,'n_explained':len(indices)} for i,j in enumerate(order)])
        def save(name): plt.savefig(FIG/(name+'.png'),dpi=600,bbox_inches='tight',facecolor='white'); plt.close()
        np.random.seed(2718); shap.summary_plot(values,display,show=False,plot_size=(6,4.5)); plt.title(t+' | MLP | OOF KernelSHAP (100 rows)'); save('mlp_shap_beeswarm_'+t)
        plt.figure(figsize=(5,3.5)); plt.barh([cols[j] for j in order[::-1]],imp[order[::-1]],color='#276D9C'); plt.xlabel('Mean |OOF SHAP| (dataset units)'); plt.title(t+' | MLP | 100 held-out rows'); save('mlp_shap_importance_'+t)
        fig,axs=plt.subplots(1,3,figsize=(9,3))
        for ax,j in zip(axs,order[:3]):
            ax.scatter(display.iloc[:,j],values[:,j],s=12,alpha=.6); ax.axhline(0,color='gray',lw=.7); ax.set_xlabel(cols[j]); ax.set_ylabel('OOF SHAP contribution')
        fig.suptitle(t+' | MLP | KernelSHAP dependence'); fig.tight_layout(); save('mlp_shap_dependence_'+t)
result=pd.DataFrame(rows); result.to_csv(OUT/'mlp_shap_importance.csv',index=False)
(OUT/'mlp_shap_selection.json').write_text(json.dumps(selection,indent=2),encoding='utf8'); (OUT/'mlp_shap_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')