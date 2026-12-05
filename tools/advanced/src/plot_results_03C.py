"""Actual advanced-validation figures; SVG and PNG300dpi, sources and hashes."""
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cutils import *
plt.rcParams.update({'font.size':9,'svg.hashsalt':'QSAR03C2026','axes.spines.top':False,'axes.spines.right':False})
COLORS=['#176b87','#a64332'];manifest=[]
def read(n):return json.loads((R/n).read_text())
def save(fig,num,title,caption,sources):
 stem=f'Figure_03C_{num:02d}';fig.suptitle(title,fontsize=11);fig.tight_layout(rect=(0,0,1,.94));paths=[]
 for ext in ['svg','png']:
  p=R/'figures'/f'{stem}.{ext}';fig.savefig(p,dpi=300,bbox_inches='tight',metadata=({'Date':None,'Creator':'QSAR03C'} if ext=='svg' else {'Software':'QSAR03C','Description':title}));paths.append(p)
 manifest.append({'figure_id':stem,'title':title,'caption_AR':caption,'PNG_path':str(paths[1].relative_to(R)),'PNG_bytes':paths[1].stat().st_size,'PNG_SHA256':sha(paths[1]),'SVG_path':str(paths[0].relative_to(R)),'SVG_bytes':paths[0].stat().st_size,'SVG_SHA256':sha(paths[0]),'PNG_DPI':300,'code_path':'src/plot_results_03C.py','code_SHA256':sha(__file__),'source_files_SHA256_JSON':canonical([{'path':s,'SHA256':sha(R/s)} for s in sources]),'scope':'post03B advanced diagnostics; primary models unchanged'});plt.close(fig)
y=read('03C_Y_Randomization_Summary.json');ad=read('03C_AD_Summary.json');u=read('03C_Uncertainty_Summary.json');pi=read('03C_Interpretation_Summary.json');rand=read('03C_Random_Split_Summary.json')
fig,axs=plt.subplots(1,2,figsize=(9,3.6))
for ax,task in zip(axs,['regression','classification']):
 s=y['tasks'][task];a=np.array([p['numerical_best_mean'] for p in s['iterations']]);b=np.array([p['chosen_mean'] for p in s['iterations']]);bins=np.histogram_bin_edges(np.r_[a,b],bins=8);ax.hist(a,bins=bins,color=COLORS[0],alpha=.65,label='Numerical best');ax.hist(b,bins=bins,histtype='step',lw=1.5,color='black',label='Chosen after tie rule');ax.axvline(s['true_numerical_best_mean'],color=COLORS[1],ls='--',label='Original true-label CV');ax.set_xlabel('Mean CV MAE (pAC50; lower better)' if task=='regression' else 'Mean CV AP (higher better)');ax.set_ylabel('Permutation count');ax.set_title(dataset(task)+' |20 full-grid permutations');ax.legend(fontsize=7)
save(fig,1,'Full-workflow Y-randomization: training CV only','توزيع أفضل متوسط من الشبكة كاملة في كل تبديل، مع الدرجة المختارة بقاعدة التعادل ودرجة التدريب الأصلية. عشرون تبديلًا لكل مشروع؛ لا تمثل المقارنة قيمة p معايرة في وجود الاعتماد الهيكلي.',['03C_Y_Randomization_Summary.json'])
fig,axs=plt.subplots(1,2,figsize=(9,3.7))
for ax,task in zip(axs,['regression','classification']):
 name=dataset(task);tr=read_csv(R/'diagnostics/AD'/f'{name}_train_nearest.csv');te=read_csv(R/'diagnostics/AD'/f'{name}_test_nearest.csv');ax.hist(tr.Tanimoto,bins=np.linspace(0,1,26),density=True,histtype='step',label='Train nearest outside own group',lw=1.5,color=COLORS[0]);ax.hist(te.max_Tanimoto,bins=np.linspace(0,1,26),density=True,alpha=.35,color=COLORS[1],label='Test nearest to training');ax.axvline(ad['tasks'][task]['threshold'],color='black',ls='--');ax.set_xlabel('Morgan2048 Tanimoto');ax.set_ylabel('Density');ax.set_title(f"{name} |AD coverage={ad['tasks'][task]['coverage']:.1%}");ax.legend(fontsize=7)
save(fig,2,'Frozen applicability-domain thresholds; all test rows retained','تشابه Morgan إلى التدريب محسوب فعليًا على دفعات 128 صفًا. الخط هو حد P05 المثبت قبل الاختبار؛ التغطية وصفية. نموذج hERG يستخدم الواصفات الست، فلا يمثل مجال Morgan فضاء النموذج ذاته أو ضمان أدائه.',['03C_AD_Summary.json','diagnostics/AD/CYP3A4_train_nearest.csv','diagnostics/AD/CYP3A4_test_nearest.csv','diagnostics/AD/hERG_train_nearest.csv','diagnostics/AD/hERG_test_nearest.csv'])
fig,axs=plt.subplots(1,2,figsize=(9,3.8))
for ax,task,cids,key in zip(axs,['regression','classification'],[['reg_15','reg_01'],['cla_15','cla_01']],['MAE','AP']):
 s=ad['tasks'][task];labels=['full','within','outside'];x=np.arange(3)
 for k,cid in enumerate(cids):
  for i,label in enumerate(labels):
   row=s['models'][cid][label];value=row['metrics'][key];pos=x[i]+(k-.5)*.32
   if value is not None:ax.bar(pos,value,width=.30,color=COLORS[k],label=('Selected' if k==0 else 'Dummy') if i==0 else None)
   else:ax.text(pos,.03,'NA',rotation=90,ha='center',transform=ax.get_xaxis_transform(),fontsize=8)
 ax.set_xticks(x,[f"{l}\nn={s['models'][cids[0]][l]['n']}" for l in labels]);ax.set_ylabel('MAE (pAC50)' if key=='MAE' else 'Average precision');ax.set_title(dataset(task));ax.legend(fontsize=8)
save(fig,3,'Full-test and inside/outside AD performance from saved predictions','مقارنة الفائز وDummy على الاختبار الكامل وداخل المجال وخارجه. لا تحذف الحالات الخارجية من النتيجة الرئيسية؛ NA تعني مقياسًا غير معرف، وليست صفرًا. أعداد المجموعات والفئات موثقة في الملخص.',['03C_AD_Summary.json'])
fig,axs=plt.subplots(1,3,figsize=(9,3.2))
for ax,key in zip(axs,['MAE','RMSE','R2']):
 for k,who in enumerate(['winner','dummy']):
  ci=u['tasks']['regression']['intervals'][who][key];cid=['reg_15','reg_01'][k];point=u['tasks']['regression']['original_full_test'][cid][key];ax.hlines(k,ci['percentile_2_5'],ci['percentile_97_5'],color=COLORS[k],lw=2);ax.scatter(point,k,color=COLORS[k],zorder=3);ax.text(.02,.92-k*.12,f"{who}: {ci['valid']}/1000 valid",transform=ax.transAxes,fontsize=7)
 ax.set_yticks([0,1],['Selected','Dummy']);ax.set_ylim(-.5,1.7);ax.set_xlabel(key+(' (pAC50)' if key!='R2' else ''));ax.set_title(key)
save(fig,4,'CYP3A4: paired scaffold-group bootstrap95% intervals','ألف محاولة bootstrap مجموعاتية مقترنة، مع multiplicity وجميع مركبات المجموعة. الخطوط مئينان 2.5 و97.5 من المحاولات الصالحة؛ النقطة مقياس الاختبار الأصلي. الفواصل مشروطة بالنموذج ولا تمثل عدم يقين إعادة التدريب أو اختبار دلالة.',['03C_Uncertainty_Summary.json','diagnostics/uncertainty/CYP3A4_bootstrap_attempts.csv'])
fig,axs=plt.subplots(4,2,figsize=(8.5,9))
for ax,key in zip(axs.flat,['AP','ROC_AUC','MCC','balanced_accuracy','precision','recall','F1','Brier']):
 for k,who in enumerate(['winner','dummy']):
  ci=u['tasks']['classification']['intervals'][who][key];cid=['cla_15','cla_01'][k];point=u['tasks']['classification']['original_full_test'][cid][key]
  if ci['valid']:
   ax.hlines(k,ci['percentile_2_5'],ci['percentile_97_5'],color=COLORS[k],lw=2)
   if point is not None:ax.scatter(point,k,color=COLORS[k],zorder=3)
  else:ax.text(.5,k,'undefined',transform=ax.get_yaxis_transform(),fontsize=7,ha='center')
  ax.text(.02,.94-k*.13,f"{who}: {ci['valid']}/1000 valid",transform=ax.transAxes,fontsize=6.5)
 ax.set_yticks([0,1],['Selected','Dummy'],fontsize=7);ax.set_ylim(-.5,1.8);ax.set_title(key+(' (lower better)' if key=='Brier' else ''),fontsize=9)
save(fig,5,'hERG: grouped bootstrap intervals; undefined metrics disclosed','فواصل hERG من ألف محاولة دون إعادة سحب لإخفاء الحالات غير المعرفة. يحفظ الملف عدد المحاولات الصالحة وغير الصالحة لكل مقياس، وفروق الفائز ناقص Dummy المقترنة. MCC وprecision للمرجع غير معرفين؛ تحسن AP لا يستلزم تحسن Brier.',['03C_Uncertainty_Summary.json','diagnostics/uncertainty/hERG_bootstrap_attempts.csv'])
b=read_csv(R/'diagnostics/uncertainty/CYP3A4_error_band.csv');band=u['descriptive_band']['half_width'];fig,axs=plt.subplots(1,2,figsize=(9,3.7))
for flag,color,label in [(True,COLORS[0],'Within AD'),(False,COLORS[1],'Outside AD')]:
 z=b[b.within_AD==flag];axs[0].scatter(z.max_Tanimoto,z.response-z.predicted,s=14,color=color,alpha=.7,label=label)
axs[0].axhline(band,color='black',ls='--');axs[0].axhline(-band,color='black',ls='--');axs[0].axhline(0,color='grey',lw=.5);axs[0].set_xlabel('Nearest training Tanimoto');axs[0].set_ylabel('Observed - predicted (pAC50)');axs[0].legend(fontsize=7);axs[0].set_title(f'Fixed symmetric half-band={band:.4f}pAC50')
for i,label in enumerate(['full','within','outside']):
 c=u['descriptive_band']['coverage'][label]
 if c['fraction'] is not None:axs[1].bar(i,c['fraction'],color=COLORS[0]);axs[1].text(i,c['fraction']+.02,f"{c['covered']}/{c['n']}",ha='center',fontsize=8)
axs[1].set_xticks(range(3),['Full','Within','Outside']);axs[1].set_ylim(0,1.12);axs[1].set_ylabel('Observed band coverage');axs[1].set_title('Descriptive coverage; no conformal guarantee')
save(fig,6,'CYP3A4: frozen OOF-residual band on saved test predictions','الحزام ±0.9437311789601975 pAC50 مشتق من OOF التدريب ومثبت قبل الاختبار. تعرض جميع البواقي والتغطية الكلية وداخل وخارج AD؛ لا ضمان conformal ولا تعديل للحزام من الاختبار.',['03C_Uncertainty_Summary.json','diagnostics/uncertainty/CYP3A4_error_band.csv'])
rel=read_csv(R/'diagnostics/uncertainty/hERG_reliability.csv');fig,axs=plt.subplots(1,2,figsize=(9,3.9))
for ax,scope in zip(axs,['OOF','holdout']):
 ax.plot([0,1],[0,1],ls='--',color='grey',lw=1)
 for cid,color,label in [('cla_15',COLORS[0],'Selected'),('cla_01',COLORS[1],'Dummy')]:
  z=rel[(rel.scope==scope)&(rel.candidate_id==cid)&(rel.n>0)];x=z.mean_score.to_numpy(dtype=float);p=z.fraction_positive.to_numpy(dtype=float);ax.plot(x,p,'o-',color=color,label=f"{label}, Brier={u['reliability']['results'][scope][cid]['Brier']:.4f}")
  for xx,yy,n in zip(x,p,z.n):ax.annotate(str(n),(xx,yy),xytext=(3,4),textcoords='offset points',fontsize=6,color=color)
 ax.set_xlim(-.02,1.02);ax.set_ylim(-.02,1.08);ax.set_xlabel('Mean raw class1 score');ax.set_ylabel('Observed positive fraction');ax.set_title(scope+' |10 fixed equal-width bins');ax.legend(fontsize=7)
save(fig,7,'hERG raw-score reliability: no test calibration or threshold change','مخططا reliability لـOOF والاختبار منفصلان، مع Brier وأعداد المركبات في الفئات غير الفارغة. الفئات الفارغة محفوظة null في CSV. درجات التصنيف الخام ليست احتمالات سريرية؛ Brier للاختبار أسوأ من Dummy رغم ترتيب AP الأفضل.',['03C_Uncertainty_Summary.json','diagnostics/uncertainty/hERG_reliability.csv'])
reg=read_csv(R/'interpretation/regression_importance.csv');fig,axs=plt.subplots(1,2,figsize=(9,5.6),gridspec_kw={'width_ratios':[2,1]});z=reg.head(20);yy=np.arange(len(z));axs[0].barh(yy,z.mean_importance.to_numpy(dtype=float),xerr=z.SD_across_fold_means_ddof0.to_numpy(dtype=float),color=COLORS[0],error_kw={'lw':.7,'capsize':2});axs[0].set_yticks(yy,z.feature);axs[0].invert_yaxis();axs[0].axvline(0,color='black',lw=.6);axs[0].set_xlabel('Validation MAE increase (pAC50)');axs[0].set_title('Top20 of all2048 tested bits');axs[1].hist(reg.mean_importance.to_numpy(dtype=float),bins=30,color=COLORS[0]);axs[1].axvline(0,color='black',lw=.6);axs[1].set_xlabel('Mean importance');axs[1].set_ylabel('Feature count');axs[1].set_title('All bits; raw signs retained')
save(fig,8,'CYP3A4 Morgan permutation importance;5folds x5repeats','أهمية تبديل جميع بصمات Morgan البالغ عددها 2048 في تحقق طيات التدريب فقط. الأعمدة أعلى عشرين متوسطًا، والخطوط SD بين متوسطات الطيات الخمس. القيم السالبة والصفرية وجميع الدرجات الخام محفوظة. قد تتصادم بيئات ذرية في البت نفسه؛ الأمثلة التدريبية ليست دليل سببية أو تعيينًا فريدًا.',['03C_Interpretation_Summary.json','interpretation/regression_importance.csv','interpretation/Morgan_top_bit_examples.csv'])
cla=read_csv(R/'interpretation/classification_importance.csv');fig,ax=plt.subplots(figsize=(7,4));yy=np.arange(len(cla));ax.barh(yy,cla.mean_importance.to_numpy(dtype=float),xerr=cla.SD_across_fold_means_ddof0.to_numpy(dtype=float),color=COLORS[0],alpha=.6,error_kw={'capsize':2});
for f in range(5):ax.scatter(cla[f'fold_{f}_mean'].to_numpy(dtype=float),yy+(f-2)*.055,s=13,label=f'fold{f}')
ax.set_yticks(yy,cla.feature);ax.invert_yaxis();ax.axvline(0,color='black',lw=.6);ax.set_xlabel('Validation AP decrease');ax.legend(fontsize=7,ncol=5,loc='lower right')
save(fig,9,'hERG descriptor permutation importance; every CV fold retained','أهمية الواصفات الست عبر خمس نسخ طيات تشخيصية تطابق OOF الأصلي ضمن 1e-8. خمس تبديلات لكل واصف وطية، مع إظهار التفاوت والطية ذات الهيمنة. الارتباط بين الواصفات يحد من التفسير؛ لا حذف ميزات أو تعديل للنموذج الرئيسي.',['03C_Interpretation_Summary.json','interpretation/classification_importance.csv'])
fig,axs=plt.subplots(1,2,figsize=(9,4))
for ax,task,key in zip(axs,['regression','classification'],['MAE','AP']):
 pri=rand['primary_scaffold_results_unchanged'][task]['models'];ran=rand['random_results'][task]['models'];x=np.arange(2)
 for k,(label,models) in enumerate([('Scaffold',pri),('Equivalence-random',ran)]):
  values=[next(m for m in models if role in m['roles'])['metrics'][key] for role in ['winner','baseline']];ax.bar(x+(k-.5)*.34,values,width=.32,color=COLORS[k],label=label)
 ax.set_xticks(x,['Selected','Dummy']);ax.set_ylabel('Test MAE (pAC50)' if key=='MAE' else 'Test AP');ax.set_title(f"{dataset(task)} |primary n={rand['primary_scaffold_results_unchanged'][task]['n_test']}; random n={rand['random_results'][task]['n_test']}");ax.legend(fontsize=7)
save(fig,10,'Exploratory split comparison: overlapping data, separate selection','مقارنة تعليمية بعد معرفة الاختبار الرئيسي، مع اختيار منفصل من شبكة كاملة داخل التدريب العشوائي فقط. يسمح Random بتشارك الهياكل ويمنع تسرب التكافؤ ويستبعد تاريخ CYP من الاختبار. تتداخل البيانات وقد تختلف النماذج المختارة؛ لا تعزل المقارنة أثر التقسيم وحده ولا تستبدل النموذج الرئيسي.',['03C_Random_Split_Summary.json'])
pd.DataFrame(manifest).to_csv(R/'03C_Figure_Manifest.csv',index=False);print(json.dumps({'figures':len(manifest),'formats':['SVG','PNG300DPI']}))
