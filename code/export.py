"""Export audit records and supplementary figures after both CV runs."""
from pathlib import Path
import datetime, json, sys, shutil
import pandas as pd
import openpyxl as xl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import pymupdf as pdf

root = Path(__file__).resolve().parent
out = root / 'analysis_outputs'
fig = root / 'figures'
base = root.parent
rec = base / 'records'
rec.mkdir(exist_ok=True)

def load(name):
    return json.loads((out / (name+'.json')).read_text('utf8'))

def frame(name):
    data = pd.read_csv(out / (name+'.csv'), float_precision='round_trip')
    if 'scheme' in data:
        data.rename(columns={'scheme':'protocol','row_id':'row_index','actual':'y_true'}, inplace=True)
        data.protocol = data.protocol.map({'random5':'A','geometry5':'B'})
    return data

def save(data, name, count):
    assert len(data) == count and not data.isna().any().any()
    data.to_csv(rec / (name+'.csv'), index=False)

# Each observation has one test fold per protocol, shared across targets.
pred = frame('oof_predictions')
wide = pred.pivot(index=['protocol','row_index','fold','target','y_true'],columns='model',values='predicted')
save(wide.add_prefix('y_pred_').reset_index(),'oof_predictions',3072)
for protocol in 'AB':
    split = pred[pred.protocol==protocol][['row_index','fold']].drop_duplicates().sort_values('row_index')
    if protocol=='B':
        split.insert(1,'geometry_group',frame('row_groups').set_index('row_id').geometry_group.loc[split.row_index].values+1)
        assert split.groupby('geometry_group').fold.nunique().max()==1
    save(split,'split_indices_protocol'+protocol,768)
save(frame('fold_metrics'),'fold_metrics',120)
pooled = frame('pooled_oof_metrics').rename(columns=lambda k:'pooled_'+k if k in ['RMSE','MAE','R2'] else k)
save(frame('metrics_summary').merge(pooled,on=['protocol','target','model']),'summary_metrics',24)
w = frame('wilcoxon_holm')
w.insert(1,'pair',w.model_a+' / '+w.model_b)
save(w,'wilcoxon_holm',30)
h = pd.concat([frame('shap_importance').drop(columns='description').assign(n_explained=768),frame('mlp_shap_importance')])
save(h,'shap_mean_abs',32)
audit = load('data_audit')
warnings = load('warnings')
log = [datetime.datetime.now().astimezone().isoformat(),json.dumps(audit,indent=2),json.dumps(warnings,indent=2)]
log.append((root/'stderr.txt').read_text('utf8'))
(rec/'run_log.txt').write_text('\n'.join(log),'utf8')
for name in ['mlp_shap_selection','all_parameters','fit_details','shap_additivity_checks','mlp_shap_checks']:
    shutil.copy(out/(name+'.json'),rec)

# Standalone Python workbook generation for offline replication.
book = xl.Workbook()
book.remove(book.active)
def sheet(name, headings, rows, widths):
    ws=book.create_sheet(name)
    ws.append(headings)
    for row in rows:
        ws.append(row)
    ws.freeze_panes='B2'
    ws.auto_filter.ref=ws.dimensions
    ws.sheet_view.showGridLines=False
    for i,width in enumerate(widths,1):
        ws.column_dimensions[get_column_letter(i)].width=width
    for i,row in enumerate(ws.rows,1):
        ws.row_dimensions[i].height=26 if i==1 else 19
        for cell in row:
            shade='163753' if i==1 else 'FDE4CB' if row[-1].value=='Yes' else 'EAF4F6' if i%2==0 else 'FFFFFF'
            cell.fill=PatternFill('solid',fgColor=shade)
            cell.font=Font(name='Calibri',size=11,bold=i==1,color='FFFFFF' if i==1 else '15324D')
            cell.alignment=Alignment(vertical='center',indent=1)
            if isinstance(cell.value,float):
                cell.number_format='0.000000000000000'
params=[]
for model, settings in load('all_parameters').items():
    for key,value in settings.items():
        prefix='model__regressor__' if model=='MLP' else 'model__'
        if key.startswith(prefix):
            params.append([model,key[len(prefix):],str(value)])
sheet('Model parameters',['Estimator','Parameter','Value'],params,[21,40,50])
gamma,iterations=[],[]
for fit in load('fit_details'):
    key=['A' if fit['scheme']=='random5' else 'B',fit['target'],fit['fold']]
    if fit['model']=='SVR':
        gamma.append(key+[fit['gamma_effective']])
    if fit['model']=='MLP':
        hit=any(all(fit[k]==item[k] for k in ['scheme','target','model','fold']) and item['category']=='ConvergenceWarning' for item in warnings)
        iterations.append(key+[fit['n_iter'],'Yes' if hit else 'No'])
heads=['Protocol','Target','Fold']
sheet('SVR gamma',heads+['Effective gamma'],gamma,[17,15,12,29])
sheet('MLP convergence',heads+['Iterations','Convergence warning'],iterations,[17,15,12,17,30])
settings={**audit['versions'],**audit['seeds'],'KernelSHAP sampling':'31415 + fold (1 through 5)','GroupKFold':'Unshuffled','Threads':1}
sheet('Environment',['Software or setting','Version or value'],list(settings.items()),[32,40])
book.save(base/'Supplementary_File_2_hyperparameter_record.xlsx')
for source,name in zip(['correlation_heatmap','manuscript_diagnostics','manuscript_shap'],['Figure2_correlation','Figure3_mlp_oof','Figure4_shap_summary']):
    shutil.copy(fig/(source+'.png'),base/(name+'.png'))


# Supplementary plates use the original, seeded plots.
doc=pdf.open()
navy=(.07,.19,.31)
teal=(.02,.41,.43)
def label(y,text,size=11,bold=False,color=navy):
    page.insert_text((38,y),text,fontsize=size,fontname='hebo' if bold else 'helv',color=color)
def plate(title):
    global page
    page=doc.new_page(width=595,height=842)
    label(36,'SUPPLEMENTARY FILE 3     /     ENB2012                                         BUILDING LOADS',10,True,teal)
    page.draw_line((38,48),(557,48),color=teal)
    label(80,title,21,True)
    label(815,'HEATING AND COOLING LOAD PREDICTION                                                    %02d'%len(doc),10,True,teal)
def plot(name,y,end):
    page.insert_image((32,y,563,end),filename=str(fig/(name+'.png')))
plate('Figure guide')
titles=['Input and target distributions']+[m+'   /   '+t for m in ['XGBoost and TreeSHAP','MLP and KernelSHAP'] for t in ['Heating load (Y1)','Cooling load (Y2)']]
for i,title in enumerate(titles):
    label(152+56*i,'%02d     %s'%(i+2,title),15,True)
    page.draw_line((38,169+56*i),(557,169+56*i),color=(.8,.87,.89))
label(481,'Reading the plots',16,True,teal)
for i,line in enumerate(['All explanations use held-out observations from shuffled five-fold cross-validation.',
'TreeSHAP covers all 768 observations per target. KernelSHAP covers 100 per target,',
'with 20 test observations and 20 training background observations per fold.',
'The beeswarms rank all inputs by mean absolute contribution. The three highest',
'ranked inputs appear in the dependence panels below each beeswarm.',
'Attributions describe model behaviour. They do not establish causal effects.',
'TreeSHAP and KernelSHAP magnitudes are not directly comparable because',
'the methods use different reference distributions and explained samples.']):
    label(520+25*i,line,11)
plate(titles[0])
plot('distributions',128,402)
label(433,'Counts across 768 simulated designs. X6 and X8 are category codes. Y1 and Y2 are loads.',10)
for j,line in enumerate(['X1    Relative compactness','X2    Surface area','X3    Wall area','X4    Roof area','X5    Overall height','X6    Orientation','X7    Glazing area','X8    Glazing area distribution','Y1    Heating load','Y2    Cooling load']):
    label(490+26*j,line,12,j>=8)
for i,title in enumerate(titles[1:]):
    plate(title)
    prefix=('mlp_' if i>=2 else '')+'shap_'
    target='_Y'+str(i%2+1)
    plot(prefix+'beeswarm'+target,94,419)
    label(439,'Each dot represents a held-out design. Colour indicates the input value. Positive contributions',10)
    label(453,'raise the prediction relative to the fold baseline. TreeSHAP and KernelSHAP scales differ.',10)
    plot(prefix+'dependence'+target,496,690)
    label(714,'The three leading inputs are shown against their model contributions. Patterns are associations,',10)
    label(728,'not causal effects. TreeSHAP and KernelSHAP magnitudes are not directly comparable.',10)
doc.set_toc([[1,t,i+2] for i,t in enumerate(titles)])
doc.save(base/'Supplementary_File_3_figure_package.pdf',deflate=True)

