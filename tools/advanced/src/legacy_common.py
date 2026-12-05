"""Frozen training utilities, exact candidate construction and primary scoring."""
import datetime,hashlib,json,os,pathlib,sys
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor,DummyClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,average_precision_score,roc_auc_score,confusion_matrix,balanced_accuracy_score,brier_score_loss
R=pathlib.Path(__file__).resolve().parents[1]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def canonical(j):return json.dumps(j,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def atomic_json(p,j):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def read_csv(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=False)
def grid():return json.loads((R/'config/candidate_grid.json').read_text())
def dataset(task):return 'CYP3A4' if task=='regression' else 'hERG'
def load_training(task):
 name=dataset(task);p=R/'training_inputs'/name;a=np.load(p/'train_features.npz',allow_pickle=False);ids=a['compound_ids'].astype(str);groups=a['group_ids'].astype(str);lab=read_csv(p/'train_labels.csv');cv=read_csv(p/'cv.csv');sp=read_csv(p/'split.csv')
 assert lab.compound_id.is_unique and set(lab.compound_id)==set(ids) and len(set(ids))==len(ids)
 labels=lab.set_index('compound_id').loc[ids,'response'].to_numpy(dtype=float);assert np.isfinite(labels).all()
 training=sp[sp.split=='train'];assert set(training.compound_id)==set(ids) and not set(groups)&set(sp.loc[sp.split=='test','group_id'])
 assert np.array_equal(a['descriptor_names'],['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds']);assert np.isin(a['X'],[0,1]).all() and np.isfinite(a['descriptors']).all()
 return {'name':name,'ids':ids,'groups':groups,'y':labels,'X':a['X'],'descriptors':a['descriptors'],'cv':cv,'descriptor_names':a['descriptor_names'].tolist()}
def view(data,representation):
 if representation=='baseline':return np.zeros((len(data['ids']),1),dtype=float)
 return data['descriptors'] if representation=='six_descriptors' else data['X']
def estimator(c):
 classes={'DummyRegressor':DummyRegressor,'DummyClassifier':DummyClassifier,'Ridge':Ridge,'LogisticRegression':LogisticRegression,'RandomForestRegressor':RandomForestRegressor,'RandomForestClassifier':RandomForestClassifier,'SVR':SVR}
 params=dict(c['params'])
 if 'cache_size_MB' in params:params['cache_size']=params.pop('cache_size_MB')
 if c['model']=='RandomForestRegressor':assert isinstance(params['max_features'],float) and params['max_features']==1.0
 m=classes[c['model']](**params)
 if c['model'] in ['Ridge','SVR','LogisticRegression']:return Pipeline([('scale',StandardScaler(with_mean=c['representation']=='six_descriptors')),('model',m)])
 return m
def scores(model,x,task):
 if task=='regression':return np.asarray(model.predict(x),dtype=float),None
 classes=np.asarray(model.classes_);pos=np.flatnonzero(classes==1);assert len(pos)==1
 return np.asarray(model.predict_proba(x)[:,pos[0]],dtype=float),{'classes':classes.tolist(),'positive_column':int(pos[0]),'positive_class':1}
def primary_metrics(y,p,task):
 y=np.asarray(y);p=np.asarray(p);assert len(y)==len(p) and np.isfinite(y).all() and np.isfinite(p).all();undefined={}
 if task=='regression':
  r2=float(r2_score(y,p)) if np.ptp(y)>0 else None
  if r2 is None:undefined['R2']='constant evaluation response'
  return {'MAE':float(mean_absolute_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':r2,'undefined_reasons':undefined}
 assert np.isin(y,[0,1]).all() and ((p>=0)&(p<=1)).all();yy=(p>=.5).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,yy,labels=[0,1]).ravel());both=len(set(y))==2
 prec=tp/(tp+fp) if tp+fp else None;rec=tp/(tp+fn) if tp+fn else None;f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None;den=(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn);mcc=(tp*tn-fp*fn)/np.sqrt(float(den)) if den else None
 for k,val in [('precision',prec),('recall',rec),('F1',f1),('MCC',mcc)]:
  if val is None:undefined[k]='zero denominator'
 ap=float(average_precision_score(y,p)) if np.sum(y)>0 else None;auc=float(roc_auc_score(y,p)) if both else None;ba=float(balanced_accuracy_score(y,yy)) if both else None
 for k,val in [('AP',ap),('ROC_AUC',auc),('balanced_accuracy',ba)]:
  if val is None:undefined[k]='evaluation class support insufficient'
 return {'AP':ap,'ROC_AUC':auc,'MCC':None if mcc is None else float(mcc),'balanced_accuracy':ba,'precision':prec,'recall':rec,'F1':f1,'prevalence':float(np.mean(y)),'Brier':float(brier_score_loss(y,p)),'TN':tn,'FP':fp,'FN':fn,'TP':tp,'confusion_matrix':[[tn,fp],[fn,tp]],'undefined_reasons':undefined}
def scaler_proof(model,x):
 if not isinstance(model,Pipeline):return {'used':False,'no_fitted_preprocessing':True}
 s=model.named_steps['scale'];expected=np.mean(x.astype(float),axis=0);n=int(s.n_samples_seen_);assert n==len(x) and np.allclose(s.mean_,expected,atol=1e-10,rtol=1e-10)
 return {'used':True,'n_samples_seen':n,'mean_matches_fit_only':True,'with_mean':bool(s.with_mean),'with_std':bool(s.with_std),'mean_SHA256':hashlib.sha256(np.asarray(s.mean_,dtype=np.float64).tobytes()).hexdigest(),'scale_SHA256':hashlib.sha256(np.asarray(s.scale_,dtype=np.float64).tobytes()).hexdigest()}
def input_fingerprint():return sha(R/'provenance/training_input_freeze.json')
def verify_checkpoint(c):
 p=R/'cv'/c['candidate_id']/'checkpoint.json'
 if not p.exists():return False
 j=json.loads(p.read_text());assert j['status']=='COMPLETED' and j['input_fingerprint']==input_fingerprint() and j['candidate']==c
 for f in j['files']:assert sha(R/f['path'])==f['sha256']
 return True
def train_guard(phase):
 events=[]
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  p=pathlib.Path(args[0]).resolve();mode=args[1];flags=args[2];reading=(isinstance(mode,str) and 'r' in mode) or (mode is None and not flags&3)
  if not reading:return
  try:rel=p.relative_to(R)
  except ValueError:return
  if rel.parts[0] in ['sealed','inputs','training_inputs']:
   ok=rel.parts[0]=='training_inputs';events.append({'utc':utc(),'path':str(rel),'allowed':ok,'phase':phase})
   if not ok:raise PermissionError('Training phase forbids '+str(rel))
 sys.addaudithook(hook);return events
