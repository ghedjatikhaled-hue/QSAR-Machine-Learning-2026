"""One educational random-holdout prediction per distinct model after its lock."""
import json,os
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from random_utils import *
root=R/'random';pre=json.loads((root/'locks/pre_test.json').read_text());assert pre['status']=='LOCKED_BEFORE_RANDOM_TEST' and sha(root/'locks/selection.json')==pre['selection_SHA256'];marker=root/'random_test_opened.json';fd=os.open(marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(fd,(json.dumps({'utc':utc(),'pre_test_SHA256':sha(root/'locks/pre_test.json')})+'\n').encode());os.close(fd);out=root/'predictions';out.mkdir(exist_ok=True);records=[];features={}
access=[];phase='VERIFY_RAW_HASHES_ONLY'
def audit(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 p=pathlib.Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];reading=('r' in mode if isinstance(mode,str) else not flags&3)
 if reading and p.is_relative_to(root/'sealed'):
  row={'utc':utc(),'path':str(p.relative_to(R)),'phase':phase,'pre_test_lock_SHA256':sha(root/'locks/pre_test.json')};access.append(row)
  with (root/'holdout_access_log.jsonl').open('a') as h:h.write(json.dumps(row)+'\n')
sys.addaudithook(audit)
for f in pre['sealed_expected']:assert sha(R/f['path'])==f['SHA256']
phase='PREDICT_RANDOM_TEST_FEATURES_AFTER_LOCK'
with threadpool_limits(limits=2):
 for task in ['regression','classification']:
  a=np.load(root/'sealed'/dataset(task)/'features.npz',allow_pickle=False);features[task]={k:a[k] for k in a.files}
 for rec in pre['models']:
  task=rec['task'];c=rec['candidate'];cid=c['candidate_id'];a=features[task];assert not set(a['compound_ids'])&set(rec['fit_ids']) and not set(a['group_ids'])&set(rec['fit_groups']);assert sha(R/rec['model_path'])==rec['model_SHA256'];m=joblib.load(R/rec['model_path']);x=np.zeros((len(a['compound_ids']),1)) if c['representation']=='baseline' else a['descriptors' if c['representation']=='six_descriptors' else 'X'];p,mapping=scores(m,x,task);dest=out/f'{cid}_before_labels.csv';pd.DataFrame({'compound_id':a['compound_ids'],'group_id':a['group_ids'],'predicted':p}).to_csv(dest,index=False,float_format='%.17g');records.append({'task':task,'candidate':c,'roles':rec['roles'],'prediction_file':str(dest.relative_to(R)),'SHA256':sha(dest),'saved_utc':utc(),'evaluation_count':1,'predict_calls':1,'probability_mapping':mapping})
 # Every random-model prediction is on disk before any random-test label parse.
 atomic_json(root/'all_predictions_before_labels.json',{'saved_utc':utc(),'records':records,'primary_test_predictions':0})
 results={};phase='PARSE_RANDOM_LABELS_AFTER_ALL_PREDICTIONS'
 for task in ['regression','classification']:
  a=features[task];lab=read_csv(root/'sealed'/dataset(task)/'labels.csv');assert lab.compound_id.is_unique and set(lab.compound_id)==set(a['compound_ids']);lab=lab.set_index('compound_id').loc[a['compound_ids']];assert np.array_equal(lab.group_id.to_numpy(),a['group_ids']);y=lab.response.to_numpy(dtype=float);models=[]
  for rec in [r for r in records if r['task']==task]:
   cid=rec['candidate']['candidate_id'];p=read_csv(R/rec['prediction_file']);assert np.array_equal(p.compound_id.to_numpy(),a['compound_ids']);p['response']=y;dest=out/f'{cid}_evaluated.csv';p.to_csv(dest,index=False,float_format='%.17g');models.append({'candidate':rec['candidate'],'roles':rec['roles'],'n':len(y),'metrics':metrics(y,p.predicted.to_numpy(dtype=float),task),'predictions_file':str(dest.relative_to(R)),'SHA256':sha(dest),'evaluation_count':1})
  results[task]={'n_test':len(y),'models':models}
summary={'status':'COMPLETED','scope':'Exploratory educational equivalence-random experiment; primary holdout already exposed, datasets overlap; not an independent test or proof that split method alone caused performance differences','split_preflight':json.loads((root/'split_preflight.json').read_text()),'random_selection_lock_SHA256':sha(root/'locks/selection.json'),'random_pre_test_lock_SHA256':sha(root/'locks/pre_test.json'),'CV_fits':json.loads((root/'locks/selection.json').read_text())['actual_CV_fits'],'random_final_refits':pre['random_final_refits'],'logical_random_holdout_evaluations':len(records),'primary_final_refits':0,'primary_holdout_predictions':0,'random_results':results,'primary_scaffold_results_unchanged':json.loads((R/'diagnostic_inputs/03B_Holdout_Metrics.json').read_text())['results'],'completed_utc':utc()};atomic_json(root/'evaluation_receipt.json',{'status':'COMPLETED','completed_utc':utc(),'logical_evaluations':len(records),'fit_calls':0,'records':records,'primary_test_predict_calls':0,'holdout_access_events':access});atomic_json(R/'03C_Random_Split_Summary.json',summary);print(json.dumps({'status':'COMPLETED','random_CV_fits':summary['CV_fits'],'random_final_refits':summary['random_final_refits'],'random_evaluations':len(records)}))
