"""Independent NumPy definitions, without sklearn metric routines."""
import numpy as np
def compute(y,p,task):
 y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float);err=y-p
 if task=='regression':return {'MAE':float(np.mean(np.abs(err))),'RMSE':float(np.sqrt(np.mean(err**2))),'R2':float(1-np.sum(err**2)/np.sum((y-y.mean())**2)) if np.ptp(y)>0 else None}
 pred=p>=.5;pos=y==1;neg=~pos;tp=int(np.sum(pred&pos));fp=int(np.sum(pred&neg));fn=int(np.sum(~pred&pos));tn=int(np.sum(~pred&neg));np_=int(pos.sum());nn=int(neg.sum())
 order=np.argsort(-p,kind='stable');z=y[order];ps=p[order];end=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(y)-1];hits=np.cumsum(z)[end];rec=hits/np_ if np_ else None
 ap=float(np.sum(np.diff(np.r_[0.,rec])*(hits/(end+1)))) if np_ else None
 ascending=np.argsort(p,kind='stable');ranks=np.empty(len(y),dtype=float);i=0
 while i<len(y):
  j=i+1
  while j<len(y) and p[ascending[j]]==p[ascending[i]]:j+=1
  ranks[ascending[i:j]]=(i+1+j)/2;i=j
 auc=float((np.sum(ranks[pos])-np_*(np_+1)/2)/(np_*nn)) if np_ and nn else None
 den=(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
 return {'AP':ap,'ROC_AUC':auc,'MCC':float((tp*tn-fp*fn)/np.sqrt(float(den))) if den else None,'balanced_accuracy':float((tp/np_+tn/nn)/2) if np_ and nn else None,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'prevalence':float(np_.__truediv__(len(y))),'Brier':float(np.mean((p-y)**2)),'TN':tn,'FP':fp,'FN':fn,'TP':tp}
def equal(a,b):
 if a is None or b is None:return a is None and b is None
 return bool(np.isclose(a,b,rtol=1e-12,atol=1e-12))
