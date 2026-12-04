"""Read-only historical evidence and educational helpers; no model deserialization."""
from pathlib import Path
import json, math, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence'; R=ROOT/'results'; R.mkdir(exist_ok=True)
checks=[]
def check(name, condition):
    checks.append({'name':name,'pass':bool(condition)})
    if not condition: raise AssertionError(name)
def near(name,a,b,atol=1e-8):
    check(name,(a is None and b is None) or (a is not None and b is not None and np.allclose(a,b,atol=atol,rtol=0,equal_nan=True)))
def read(name): return pd.read_csv(E/name,float_precision='round_trip')
def load(name): return json.loads((E/name).read_text(encoding='utf-8'))
def write(name,obj):
    (R/(name+'.json')).write_text(json.dumps({'data':obj,'checks':checks},indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(name, 'PASS', len(checks),'checks')
def reg(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if len(y)==0 or y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all(): raise ValueError('invalid regression data')
    e=y-p; sse=float(e@e); den=float(np.sum((y-y.mean())**2))
    return {'MAE':float(np.mean(abs(e))),'RMSE':math.sqrt(sse/len(y)),'R2':1-sse/den if den else None}
def ap(y,p):
    y,p=np.asarray(y),np.asarray(p,float)
    if not len(y) or len(y)!=len(p) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all(): raise ValueError('invalid classification data')
    if len(np.unique(y))<2: return None
    idx=np.argsort(-p,kind='stable'); yy=y[idx]; ss=p[idx]; ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]; tp=np.cumsum(yy)[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/tp[-1])
def cla(y,p):
    y,p=np.asarray(y),np.asarray(p,float)
    if not len(y) or len(y)!=len(p) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('invalid probabilities or labels')
    t=p>=.5; tp=int(np.sum((y==1)&t)); fp=int(np.sum((y==0)&t)); tn=int(np.sum((y==0)&~t)); fn=int(np.sum((y==1)&~t)); div=lambda n,d:n/d if d else None
    recall=div(tp,tp+fn); spec=div(tn,tn+fp); den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    # independent ROC via pairwise comparisons for small saved holdout
    pos=p[y==1]; neg=p[y==0]; auc=float(np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg))) if len(pos) and len(neg) else None
    return {'AP':ap(y,p),'ROC_AUC':auc,'MCC':div(tp*tn-fp*fn,den),'balanced_accuracy':(recall+spec)/2 if recall is not None and spec is not None else None,'precision':div(tp,tp+fp),'recall':recall,'F1':div(2*tp,2*tp+fp+fn),'prevalence':float(y.mean()),'Brier':float(np.mean((p-y)**2)),'TN':tn,'FP':fp,'FN':fn,'TP':tp,'confusion_matrix':[[tn,fp],[fn,tp]]}
