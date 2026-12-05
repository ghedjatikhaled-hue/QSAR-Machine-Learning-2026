"""03C procedural scopes and exact frozen03B estimator/scoring reuse."""
import os,sys,pathlib,json,hashlib
import numpy as np
from legacy_common import R,utc,sha,atomic_json,canonical,read_csv,grid,dataset,load_training,view,estimator,scores,primary_metrics,scaler_proof
METRICS={'regression':['MAE','RMSE','R2'],'classification':['AP','ROC_AUC','MCC','balanced_accuracy','precision','recall','F1','Brier']}
def metrics(y,p,task):
 if len(y)==0:return {**{k:None for k in METRICS[task]},'undefined_reasons':{k:'empty subset' for k in METRICS[task]}}
 m=primary_metrics(y,p,task)
 if task=='classification' and len(np.unique(y))<2:
  for k in ['AP','ROC_AUC','balanced_accuracy']:m[k]=None;m['undefined_reasons'][k]='03C conservative rule: both observed classes required'
 return m
def hash_ids(ids):return hashlib.sha256(('\n'.join(map(str,ids))+'\n').encode()).hexdigest()
def choose(rows,task):
 metric='MAE' if task=='regression' else 'AP';direction=1 if task=='regression' else -1
 best=min(rows,key=lambda x:direction*x['mean'])["mean"];tied=[x for x in rows if abs(x['mean']-best)<=1e-4]
 order=['DummyRegressor','Ridge','RandomForestRegressor','SVR'] if task=='regression' else ['DummyClassifier','LogisticRegression','RandomForestClassifier']
 tied.sort(key=lambda x:(order.index(x['candidate']['model']),['baseline','six_descriptors','Morgan2048'].index(x['candidate']['representation']),canonical(x['candidate']['params'])))
 return {'metric':metric,'direction':'minimize' if task=='regression' else 'maximize','numerical_best_mean':best,'chosen_mean':tied[0]['mean'],'winner':tied[0]['candidate'],'ties':tied,'tolerance':1e-4}
def gate(phase,allowed):
 events=[];workspace=R.parent;venv=pathlib.Path(sys.prefix).resolve() if sys.prefix!=sys.base_prefix else workspace/'QSAR_Batch_01B/.venv'
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  p=pathlib.Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
  reading=('r' in mode if isinstance(mode,str) else not flags&3)
  if not reading:return
  try:rel=p.relative_to(workspace)
  except ValueError:return
  if p.is_relative_to(venv.resolve()):return
  if p.is_relative_to(R):
   r=p.relative_to(R);ok=any(r==pathlib.Path(a) or r.is_relative_to(pathlib.Path(a)) for a in allowed)
  else:ok=False;r=rel
  events.append({'path':str(r),'allowed':ok})
  if not ok:raise PermissionError(phase+' forbids read '+str(p))
 sys.addaudithook(hook);return events
def check_checkpoint(out,fingerprint,candidate):
 p=out/'checkpoint.json'
 if not p.exists():return False
 j=json.loads(p.read_text());assert j['status']=='COMPLETED' and j['fingerprint']==fingerprint and j['candidate']==candidate
 for f in j['files']:assert sha(out/f['name'])==f['SHA256']
 return True
def checkpoint(out,fingerprint,candidate):
 atomic_json(out/'checkpoint.json',{'status':'COMPLETED','completed_utc':utc(),'fingerprint':fingerprint,'candidate':candidate,'files':[{'name':p.name,'SHA256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file() and p.name not in ['checkpoint.json','FAILED.json']]})
