"""Verify full educational CV, lock, diagnostic-only full random-train refits, pre-test lock."""
import json,warnings
import numpy as np,joblib
from threadpoolctl import threadpool_limits
from random_utils import *
from independent_metrics import compute,equal
root=R/'random';(root/'locks').mkdir(exist_ok=True);assert not (root/'locks/selection.json').exists() and not (root/'locks/pre_test.json').exists(),'Refuse overwrite';events=random_guard('RANDOM_SELECTION_AND_REFIT');fingerprint=random_freeze();selections={};checks=0
for task in ['regression','classification']:
 d=random_training(task);rows=[]
 for c in [c for c in grid() if c['task']==task]:
  out=root/'cv'/c['candidate_id'];assert check_checkpoint(out,fingerprint,c);j=json.loads((out/'summary.json').read_text());o=np.load(out/'OOF.npz',allow_pickle=False);assert np.array_equal(o['compound_ids'],d['ids']) and np.array_equal(o['observed'],d['y']);metrows=json.loads((out/'fold_metrics.json').read_text());primary=[]
  for row in metrows:
   mask=o['fold']==row['fold'];m=compute(o['observed'][mask],o['predicted'][mask],task)
   for key in METRICS[task]:assert equal(row[key],m[key]);checks+=1
   primary.append(m['MAE' if task=='regression' else 'AP'])
  assert abs(np.mean(primary)-j['mean'])<1e-12;rows.append(j)
 selections[task]=choose(rows,task)
selection={'status':'LOCKED','locked_utc':utc(),'fingerprint':fingerprint,'candidate_count':44,'actual_CV_fits':sum(json.loads((root/'cv'/c['candidate_id']/'summary.json').read_text())['CV_fits'] for c in grid()),'independent_metric_comparisons':checks,'selection':selections,'threshold':0.5,'threshold_operator':'>=','primary_models_or_parameters_changed':False};atomic_json(root/'locks/selection.json',selection)
models=[]
with threadpool_limits(limits=2):
 for task in ['regression','classification']:
  d=random_training(task);winner=selections[task]['winner'];baseline=next(c for c in grid() if c['candidate_id']==('reg_01' if task=='regression' else 'cla_01'));candidates={c['candidate_id']:c for c in [winner,baseline]}
  for cid,c in candidates.items():
   x=view(d,c['representation']);m=estimator(c)
   with (root/'models/final_fit_events.jsonl').open('a') as h:h.write(json.dumps({'event':'fit_started','candidate':cid,'task':task,'utc':utc(),'purpose':'random educational experiment, not main final model'})+'\n')
   with warnings.catch_warnings(record=True) as ws:warnings.simplefilter('always');m.fit(x,d['y'])
   assert not ws,'Unexpected random refit warning';dest=root/'models'/f'{cid}.joblib';joblib.dump(m,dest,compress=3);models.append({'task':task,'candidate':c,'roles':(['winner'] if cid==winner['candidate_id'] else [])+(['baseline'] if cid==baseline['candidate_id'] else []),'model_path':str(dest.relative_to(R)),'model_SHA256':sha(dest),'fit_ids':d['ids'].tolist(),'fit_groups':sorted(set(d['groups'])),'scaler':scaler_proof(m,x),'warnings':[]})
   with (root/'models/final_fit_events.jsonl').open('a') as h:h.write(json.dumps({'event':'fit_completed','candidate':cid,'utc':utc()})+'\n')
pre={'status':'LOCKED_BEFORE_RANDOM_TEST','locked_utc':utc(),'selection_SHA256':sha(root/'locks/selection.json'),'fingerprint':fingerprint,'models':models,'threshold':0.5,'threshold_operator':'>=','score_mode':'raw class1 probability','sealed_expected':json.loads((R/'provenance/random_input_freeze.json').read_text())['sealed_expected'],'primary_final_refits':0,'random_final_refits':len(models),'random_holdout_opened':False};atomic_json(root/'locks/pre_test.json',pre);atomic_json(root/'locks/access_log.json',{'all_allowed':all(x['allowed'] for x in events),'events':events,'random_test_read':False});print(json.dumps({'status':'RANDOM_LOCKED','CV_fits':selection['actual_CV_fits'],'random_final_refits':len(models),'independent_comparisons':checks}))
