"""Extend the archived v1.0.0 supplements without replacing original pages or sheets."""
from pathlib import Path
import shutil
import pandas as pd
import openpyxl as xl
from openpyxl.styles import Font,PatternFill,Alignment
import pymupdf as pdf

root=Path(__file__).resolve().parent.parent
rec=root/'records'
sup=root/'supplementary'
fig=root/'code/figures'
for name in ['Figure3_mlp_oof_A_vs_B.png','Figure5_geometry_rmse.png']:
    shutil.copy(fig/name,root/'figures')
x=next(sup.glob('Supplementary_File_2*.xlsx'))
book=xl.load_workbook(x)
name='MLP convergence sensitivity'
if name in book.sheetnames: del book[name]
ws=book.create_sheet(name)
ws.freeze_panes='D2'
ws.sheet_view.showGridLines=False
ws.append(['Protocol','Target','Fold','Iterations\noriginal','Iterations\nextended','Warning\noriginal','Warning\nextended','RMSE\noriginal','RMSE\nextended','Difference\nextended − original'])
df=pd.read_csv(rec/'mlp_convergence_sensitivity.csv')
for r in df.itertuples(index=False):
    ws.append([*r[:5],*['Yes' if v else 'No' for v in r[5:7]],*r[7:10]])
for j,c in enumerate('ABCDEFGHIJ'):
    ws.column_dimensions[c].width=[14,12,10,15,15,14,14,16,16,24][j]
for i,row in enumerate(ws.rows,1):
    ws.row_dimensions[i].height=36 if i==1 else 19
    for c in row:
        c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
        c.font=Font(name='Calibri',size=11,bold=i==1,color='FFFFFF' if i==1 else '173650')
        c.fill=PatternFill('solid',fgColor='163753' if i==1 else 'FFDEBC' if c.value=='Yes' else 'E6F3F6' if i%2==0 else 'FFFFFF')
        if i>1 and c.column>=8:c.number_format='0.000000'
ws.auto_filter.ref=ws.dimensions
book.save(x)
def update_guide(doc,toc):
    page=doc[0]
    for rect in [(20,95,570,450),(20,720,570,790)]:
        page.add_redact_annot(rect)
    page.apply_redactions()
    for _,title,num in toc:
        y=123+37*(num-1)
        page.insert_text((38,y),f'{num:02d}',fontsize=13,fontname='hebo',color=(.02,.41,.43))
        page.insert_text((82,y),title,fontsize=13,fontname='hebo',color=(.07,.19,.31))
        page.draw_line((38,y+11),(557,y+11),color=(.8,.87,.89))
    doc.set_toc(toc)

p=next(sup.glob('Supplementary_File_3*.pdf'))
doc=pdf.open(p)
if len(doc) in (6,9):
    if len(doc)==9:
        doc.delete_pages(6,8)

    titles=['MLP residuals   /   Protocol A','Geometry RMSE   /   Protocol C','MLP convergence sensitivity']
    toc=[[1,'Figure guide',1]]+[r for r in doc.get_toc() if 2<=r[2]<=6]
    navy=(.07,.19,.31)
    teal=(.02,.41,.43)
    for i,t in enumerate(titles):
        toc.append([1,t,i+7])
        page=doc.new_page(width=595,height=842)
        page.insert_text((38,36),'SUPPLEMENTARY FILE 3     /     ENB2012',fontsize=10,fontname='hebo',color=teal)
        page.draw_line((38,48),(557,48),color=teal)
        page.insert_text((38,82),t,fontsize=21,fontname='hebo',color=navy)
        f=['residuals','logo','convergence'][i]
        page.insert_image((24,135,571,135+[224,340,340][i]),filename=str(fig/('review_'+f+'.png')))
        caption=['Residuals equal the observed load minus the out-of-fold MLP prediction. The dashed line marks zero. Y1 denotes heating and Y2 denotes cooling.',
        'Each row shows one held-out geometry (64 designs). Both panels use the same logarithmic colour scale. RF denotes random forest. Cell values are RMSE in the original target units.',
        'Paired fold RMSE for the original limits (3,000 iterations and 100,000 function evaluations) and extended limits (20,000 and 200,000). Both runs use the same splits and seed. Overlapping markers indicate similar values.'][i]
        assert page.insert_textbox((38,[395,510,510][i],557,700),caption,fontsize=11,color=navy)>0
        page.insert_text((38,815),'HEATING AND COOLING LOAD PREDICTION                                                    0'+str(7+i),fontsize=10,fontname='hebo',color=teal)
    update_guide(doc,toc)
    content=doc.tobytes(deflate=True,garbage=3)
    doc.close()
    p.write_bytes(content)
else:
    assert len(doc)==9
