from common import *
from sklearn.metrics import mean_absolute_error, r2_score, brier_score_loss
out={}; H=load('holdout_metrics.json')
for task,fn,name in [('regression',reg,'CYP3A4'),('classification',cla,'hERG')]:
    ids=set(read(name+'_split.csv').query("split=='test'").compound_id)
    for m in H['results'][task]['models']:
        k=m['candidate_id']; h=read(k+'_holdout.csv');check(k+' exact IDs',h.compound_id.is_unique and set(h.compound_id)==ids);check(k+' prediction SHA',hashlib.sha256((E/(k+'_holdout.csv')).read_bytes()).hexdigest()==m['predictions_SHA256']); vals=fn(h.response,h.predicted)
        for metric,v in vals.items():near(k+' '+metric,v,m['metrics'][metric])
        if task=='classification':near(k+' AP library',vals['AP'],average_precision_score(h.response,h.predicted));near(k+' ROC library',vals['ROC_AUC'],roc_auc_score(h.response,h.predicted));near(k+' Brier library',vals['Brier'],brier_score_loss(h.response,h.predicted));check(k+' threshold',(h.predicted_class==(h.predicted>=.5).astype(int)).all())
        else:near(k+' MAE library',vals['MAE'],mean_absolute_error(h.response,h.predicted));near(k+' R2 library',vals['R2'],r2_score(h.response,h.predicted,force_finite=False))
        out[k]=vals
v=read('reg_15_oof.csv'); q2=1-float(np.sum((v.observed-v.predicted)**2)/np.sum((v.observed-v.fold_fit_y_mean)**2)); near('Q2 formula',q2,load('reg_15_summary.json')['pooled_OOF_diagnostic']['Q2_fold_training_mean']);out['Q2']=q2
check('constant R2 null',reg([1,1],[2,2])['R2'] is None);check('MCC/precision undefined',cla([0,1],[.1,.1])['MCC'] is None and cla([0,1],[.1,.1])['precision'] is None);near('tied AP prevalence',ap([0,1,0,0],[.2]*4),.25);check('one-class ROC null',cla([0,0],[.2,.4])['ROC_AUC'] is None)
for name,fun,args in [('bad lengths',reg,([1],[2,3])),('nonfinite',reg,([1],[float('nan')])),('bad labels',cla,([2],[.2]))]:
    try:fun(*args)
    except ValueError:check(name,True)
    else:check(name,False)
write('ch14',out)
