"""Regenerate monochrome illustrations from verified historical CSV/JSON evidence."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
import io,csv
F=ROOT/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','savefig.facecolor':'white','axes.prop_cycle':matplotlib.cycler(color=['black','0.35','0.65'])})
items=[]
def save(fig,name,sources,description):
    fig.tight_layout();fig.savefig(F/(name+'.svg'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
    items.append({'figure':name,'sources':sources,'scope':'historical evidence, no research fit or predict','description':description,'generator':'code/figures.py'})
s=load('split_summary.json');fig,ax=plt.subplots(figsize=(6.6,3.4));a=s['hERG_all_candidates'][0];b=s['hERG_all_candidates'][1];v=[100*a['largest_group_fraction'],100*b['largest_group_fraction'],100*b['CV'][0]['largest_group_fraction']];bars=ax.bar(['Preliminary\nholdout','Locked\nholdout','CV fold 0'],v,color=['.35','.85','.55'],edgecolor='k',hatch=['//','','..']);ax.set_ylim(0,107);ax.set_ylabel('Largest group / subset (%)');ax.axhline(25,color='k',ls='--',lw=1,label='Holdout-only cap');ax.bar_label(bars,fmt='%.2f%%',padding=3);ax.legend(frameon=False,loc='upper center');save(fig,'Fig_11_01',['split_summary.json'],'Group concentration, prefit split design')
d=read('candidate_summary.csv');
for task,col,num in [('regression','mean_MAE',12),('classification','mean_AP',13)]:
    q=d[d.task==task].reset_index(drop=True);fig,ax=plt.subplots(figsize=(8.2,3.7));v=q[col];colors=['.2' if r=='baseline' else '.8' if r=='six_descriptors' else 'white' for r in q.representation];bars=ax.bar(q.candidate_id,v,color=colors,edgecolor='black',linewidth=.7);[p.set_hatch('//') for p,r in zip(bars,q.representation) if r=='Morgan2048'];ax.axhline(v.iloc[0],ls='--',color='black',lw=1);ax.tick_params(axis='x',rotation=65,labelsize=8);ax.set_ylabel('Mean CV MAE (pAC50)' if num==12 else 'Mean CV Average Precision');ax.set_xlabel('Frozen candidate ID');from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='.2',label='Dummy'),Patch(facecolor='.8',edgecolor='k',label='6 descriptors'),Patch(facecolor='white',edgecolor='k',hatch='//',label='Morgan2048')],frameon=False,ncol=3,fontsize=9);save(fig,f'Fig_{num}_01',['candidate_summary.csv'],'All archived candidate means; no test selection')
h=read('reg_15_holdout.csv');fig,axs=plt.subplots(1,2,figsize=(7.6,3.6));lo=min(h.response.min(),h.predicted.min())-.1;hi=max(h.response.max(),h.predicted.max())+.1;axs[0].scatter(h.response,h.predicted,s=10,facecolors='none',edgecolors='k',alpha=.65);axs[0].plot([lo,hi],[lo,hi],'k--',lw=1);axs[0].set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Observed pAC50',ylabel='Predicted pAC50');axs[0].set_aspect('equal',adjustable='box');axs[1].scatter(h.predicted,h.response-h.predicted,s=10,facecolors='none',edgecolors='k',alpha=.65);axs[1].axhline(0,ls='--',color='k',lw=1);axs[1].set(xlabel='Predicted pAC50',ylabel='Residual (observed - predicted)');save(fig,'Fig_14_01',['reg_15_holdout.csv'],'Regression prediction and residuals')
fig,axs=plt.subplots(1,2,figsize=(7.6,3.5));
for key,label,ls in [('cla_15','Random Forest','-'),('cla_01','Dummy','--')]:
    h=read(key+'_holdout.csv');fpr,tpr,_=roc_curve(h.response,h.predicted);pr,re,_=precision_recall_curve(h.response,h.predicted);axs[0].plot(fpr,tpr,color='k',ls=ls,label=label);axs[1].step(re,pr,where='post',color='k',ls=ls,label=label)
for ax,x,y in [(axs[0],'False positive rate','True positive rate'),(axs[1],'Recall','Precision')]:ax.set(xlabel=x,ylabel=y,xlim=(0,1.02),ylim=(0,1.04));ax.legend(frameon=False,fontsize=9)
save(fig,'Fig_14_02',['cla_15_holdout.csv','cla_01_holdout.csv'],'ROC and precision–recall curves, locked scores')
fig,axs=plt.subplots(1,2,figsize=(6.6,3.4));
for ax,key,label in zip(axs,['cla_15','cla_01'],['Random Forest','Dummy']):
    h=read(key+'_holdout.csv');m=np.array(cla(h.response,h.predicted)['confusion_matrix']);ax.imshow(m,cmap='Greys',vmin=0,vmax=541);ax.set_xticks([0,1],['Inactive','Inhibitor']);ax.set_yticks([0,1],['Inactive','Inhibitor']);ax.set_xlabel('Predicted');ax.set_ylabel('Observed');ax.set_title(label)
    for i in range(2):
        for j in range(2):ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>300 else 'black',fontweight='bold')
save(fig,'Fig_14_03',['cla_15_holdout.csv','cla_01_holdout.csv'],'Confusion matrices, threshold 0.5')
cv=read('cv_results.csv');fig,axs=plt.subplots(1,2,figsize=(7.6,3.4));
for ax,pre,metric in [(axs[0],'reg','MAE'),(axs[1],'cla','AP')]:
    for n,label,style in [(15,'Winner','o-'),(1,'Dummy','s--')]:q=cv[cv.candidate_id==f'{pre}_{n:02}'].sort_values('fold');ax.plot(q.fold,q[metric],style,color='k',mfc='white',label=label)
    ax.set(xticks=range(5),xlabel='CV fold',ylabel=metric+(' (pAC50)' if pre=='reg' else ''));ax.legend(frameon=False)
save(fig,'Fig_15_01',['cv_results.csv'],'Foldwise performance of locked candidates')
Y=load('y_randomization.json');fig,axs=plt.subplots(1,2,figsize=(7.6,3.4));
for ax,t,metric in zip(axs,['regression','classification'],['CV MAE (pAC50)','CV AP']):q=Y['tasks'][t];a=[v['numerical_best_mean'] for v in q['iterations']];ax.plot(range(1,21),a,'ko',mfc='white',ms=4,label='Permuted');ax.axhline(q['true_numerical_best_mean'],color='k',ls='-',label='Original');ax.set(xlabel='Permutation',ylabel=metric,xticks=[1,5,10,15,20]);ax.legend(frameon=False,fontsize=9)
save(fig,'Fig_16_01',['y_randomization.json'],'All 20 archived permutations per task')
fig,axs=plt.subplots(1,2,figsize=(7.6,3.4));
for ax,name,key in zip(axs,['CYP3A4','hERG'],['MAE','AP']):q=read(name+'_bootstrap.csv');ax.hist(q['difference_'+key],bins=25,color='.8',edgecolor='k',lw=.5);ax.axvline(0,color='k',ls='--');ax.set(xlabel='Winner - Dummy '+key,ylabel='Bootstrap count')
save(fig,'Fig_16_02',['CYP3A4_bootstrap.csv','hERG_bootstrap.csv'],'Paired scaffold bootstrap differences')
fig,axs=plt.subplots(1,2,figsize=(7.6,3.4));A=load('ad_summary.json');
for ax,name,t in zip(axs,['CYP3A4','hERG'],['regression','classification']):q=read(name+'_test_nearest.csv');ax.hist(q.max_Tanimoto,bins=np.linspace(0,1,21),color='.8',edgecolor='k');ax.axvline(A['tasks'][t]['threshold'],color='k',ls='--',label='Frozen cutoff');ax.set(xlim=(0,1),xlabel='Max Tanimoto to training',ylabel='Test count',title=name);ax.legend(frameon=False,fontsize=8)
save(fig,'Fig_17_01',['ad_summary.json','CYP3A4_test_nearest.csv','hERG_test_nearest.csv'],'AD coverage, same-source test')
q=read('error_band.csv');w=load('uncertainty.json')['descriptive_band']['half_width'];fig,ax=plt.subplots(figsize=(5.4,4.3));lo=min(q.predicted.min(),q.response.min())-.2;hi=max(q.predicted.max(),q.response.max())+.2;v=np.array([lo,hi]);ax.fill_between(v,v-w,v+w,color='.9',label='Descriptive band');ax.plot(v,v,'k--',lw=1);ax.scatter(q.loc[q.covered,'predicted'],q.loc[q.covered,'response'],s=12,facecolors='none',edgecolors='k',label='Covered');ax.scatter(q.loc[~q.covered,'predicted'],q.loc[~q.covered,'response'],s=26,color='k',marker='x',label='Outside band');ax.set(xlabel='Predicted pAC50',ylabel='Observed pAC50',xlim=(lo,hi),ylim=(lo,hi));ax.legend(frameon=False,fontsize=8);save(fig,'Fig_17_02',['error_band.csv','uncertainty.json'],'Descriptive symmetric residual band; not conformal')
q=read('reliability.csv');fig,ax=plt.subplots(figsize=(5.4,4.3));ax.plot([0,1],[0,1],'k:',label='Ideal');
for scope,sty in [('OOF','o-'),('holdout','s--')]:a=q[(q.scope==scope)&(q.candidate_id=='cla_15')&(q.n>0)];ax.plot(a.mean_score,a.fraction_positive,sty,color='k',mfc='white',label=scope)
ax.set(xlabel='Mean raw score in bin',ylabel='Observed positive fraction',xlim=(0,1.02),ylim=(0,1.04));ax.legend(frameon=False);save(fig,'Fig_17_03',['reliability.csv'],'Reliability for winner, nonempty fixed bins')
for key,num,xlab,k in [('cla',1,'Mean AP decrease',6),('reg',2,'Mean MAE increase (pAC50)',10)]:q=read(key+'_importance.csv').nlargest(k,'mean_importance').sort_values('mean_importance');fig,ax=plt.subplots(figsize=(6.8,3.8));ax.barh(q.feature,q.mean_importance,xerr=q.SD_across_fold_means_ddof0,color='.7',edgecolor='k',error_kw={'ecolor':'k','capsize':2,'lw':.9});ax.axvline(0,color='k',lw=.7);ax.set_xlabel(xlab);save(fig,f'Fig_18_0{num}',[key+'_importance.csv'],'Permutation importance, SD of fold means (not CI)')
# Real archived structural environment; verify bit and atom mapping before drawing.
q=read('bit_examples.csv');v=q[q.bit==1603].iloc[0];mol=Chem.MolFromSmiles(v.canonical_smiles);assert mol is not None;ao=rdFingerprintGenerator.AdditionalOutput();ao.AllocateBitInfoMap();gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True);gen.GetFingerprint(mol,additionalOutput=ao);assert (int(v.center_atom),int(v.radius)) in ao.GetBitInfoMap()[1603];center=int(v.center_atom);bonds=list(Chem.FindAtomEnvironmentOfRadiusN(mol,int(v.radius),center));atoms={center};
for b in bonds:
    bond=mol.GetBondWithIdx(b);atoms.update([bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()])
for fmt in ['svg','png']:
    drawer=rdMolDraw2D.MolDraw2DSVG(900,420) if fmt=='svg' else rdMolDraw2D.MolDraw2DCairo(1800,840);op=drawer.drawOptions();op.useBWAtomPalette();op.setHighlightColour((.65,.65,.65));op.addAtomIndices=False;op.clearBackground=True;drawer.DrawMolecule(mol,highlightAtoms=sorted(atoms),highlightBonds=bonds,highlightAtomColors={a:(.75,.75,.75) for a in atoms},highlightBondColors={a:(.55,.55,.55) for a in bonds},legend='Training example: Morgan bit 1603, radius 1');drawer.FinishDrawing();b=drawer.GetDrawingText();
    if fmt=='svg':(F/'Fig_18_03.svg').write_text(b,encoding='utf-8')
    else:Image.open(io.BytesIO(b)).convert('L').save(F/'Fig_18_03.png',dpi=(300,300))
items.append({'figure':'Fig_18_03','sources':['bit_examples.csv'],'scope':'training-only environment example, not unique or causal','description':'RDKit atom environment verified against bitInfoMap, monochrome highlight','generator':'code/figures.py'})
# Force raster files to grayscale; verify no chromatic information in vector sources separately.
for row in items:
    for ext in ['png','svg']:
        path=F/(row['figure']+'.'+ext)
        if ext=='png':
            with Image.open(path) as im:
                a=np.asarray(im.convert('RGB'));assert np.array_equal(a[:,:,0],a[:,:,1]) and np.array_equal(a[:,:,1],a[:,:,2]); assert abs(im.info.get('dpi',(0,0))[0]-300)<1
        row[ext+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
(ROOT/'results'/'figure_manifest.json').write_text(json.dumps(items,indent=2,ensure_ascii=False),encoding='utf-8');print(len(items),'figures, PNG/SVG verified')
