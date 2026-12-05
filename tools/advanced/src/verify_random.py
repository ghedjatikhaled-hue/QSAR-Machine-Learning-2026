"""Check exploratory split historical/equivalence gates, all CV metrics and one evaluation."""
import json
import numpy as np,pandas as pd
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,StratifiedGroupKFold
from random_utils import *
from independent_metrics import compute,equal
root=R/'random';checks=[]
def check(ok,label):
 checks.append({'test':label,'status':'PASS' if bool(ok) else 'FAIL'})
 if not ok:atomic_json(R/'provenance/random_verification.json',{'status':'FAIL','tests':checks});raise AssertionError(label)
freeze=json.loads((R/'provenance/random_input_freeze.json').read_text());fp=random_freeze();selection=json.loads((root/'locks/selection.json').read_text());pre=json.loads((root/'locks/pre_test.json').read_text());receipt=json.loads((root/'evaluation_receipt.json').read_text());summary=json.loads((R/'03C_Random_Split_Summary.json').read_text());fits=0
for f in freeze['sealed_expected']+freeze['source_inputs_expected']:check(sha(R/f['path'])==f['SHA256'],'random/frozen_source_or_sealed/'+f['path'])
for p,h in freeze['full_source_membership_SHA256'].items():check(sha(R/p)==h,'random/membership_locked/'+p)
for task in ['regression','classification']:
 d=random_training(task);name=dataset(task);membership=read_csv(root/f'{name}_membership.csv');tr=membership[membership.split=='train'];te=membership[membership.split=='test'];check(not set(tr.equivalence_key)&set(te.equivalence_key) and not set(tr.compound_id)&set(te.compound_id),name+'/equivalence_and_ID_disjoint');check(set(d['ids'])==set(tr.compound_id),name+'/random_training_ids')
 eq=membership.equivalence_key.to_numpy(dtype=str);allids=membership.compound_id.to_numpy(dtype=str);s=summary['split_preflight']['tasks'][task];clean=read_csv(root/'inputs'/name/'clean02A.csv').set_index('compound_id').loc[allids];yy=clean.response.to_numpy(dtype=float)
 if task=='regression':
  forced=membership.forced_historical_equivalence_train.astype(str).str.lower().eq('true').to_numpy();eligible=np.flatnonzero(~forced);forcedix=np.flatnonzero(forced);fi,vi=next(GroupShuffleSplit(1,test_size=.2*len(allids)/len(eligible),random_state=s['selected_seed_or_fold']).split(eligible,groups=eq[eligible]));rtr=np.sort(np.r_[forcedix,eligible[fi]]);rte=np.sort(eligible[vi])
 else:rtr,rte=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(allids)),yy,eq))[s['selected_seed_or_fold']]
 check(set(allids[rtr])==set(tr.compound_id) and set(allids[rte])==set(te.compound_id),name+'/literal_equivalence_key_split_reproduced')
 train_eq=membership.set_index('compound_id').loc[d['ids'],'equivalence_key'].to_numpy(dtype=str);splitter=GroupKFold(s['cv_folds']) if task=='regression' else StratifiedGroupKFold(s['cv_folds'],shuffle=True,random_state=42)
 for f,(fi,vi) in enumerate(splitter.split(np.zeros(len(d['ids'])),d['y'],train_eq)):
  check(set(d['ids'][fi])==set(d['cv'][(d['cv'].fold==f)&(d['cv'].role=='fit')].compound_id) and set(d['ids'][vi])==set(d['cv'][(d['cv'].fold==f)&(d['cv'].role=='validation')].compound_id),name+f'/literal_equivalence_key_CV_reproduced/{f}')
 if task=='regression':check(not te.development_only.astype(str).str.lower().eq('true').any() and not te.forced_historical_equivalence_train.astype(str).str.lower().eq('true').any(),name+'/no_historical_exposed_group_in_test')
 rows=[];cv=d['cv'];lookup={s:i for i,s in enumerate(d['ids'])}
 for c in [c for c in grid() if c['task']==task]:
  out=root/'cv'/c['candidate_id'];check(check_checkpoint(out,fp,c),c['candidate_id']+'/checkpoint');o=np.load(out/'OOF.npz',allow_pickle=False);check(np.array_equal(o['compound_ids'],d['ids']) and np.array_equal(o['observed'],d['y']),c['candidate_id']+'/OOF_alignment');audits=json.loads((out/'fit_audit.json').read_text());met=json.loads((out/'fold_metrics.json').read_text());events=[json.loads(l) for l in (out/'fit_events.jsonl').read_text().splitlines()];check(len(events)==2*len(met) and [e['event'] for e in events]==['fit_started','fit_completed']*len(met),c['candidate_id']+'/actual_fit_pairs');fits+=len(met)
  for row in met:
   f=row['fold'];mask=o['fold']==f;ii=np.array([lookup[s] for s in cv[(cv.fold==f)&(cv.role=='fit')].compound_id]);jj=np.array([lookup[s] for s in cv[(cv.fold==f)&(cv.role=='validation')].compound_id]);check(set(np.flatnonzero(mask))==set(jj) and not set(d['groups'][ii])&set(d['groups'][jj]),c['candidate_id']+f'/{f}/equivalence_group_CV');check(set(audits[f]['fit_ids'])==set(d['ids'][ii]) and set(audits[f]['validation_ids'])==set(d['ids'][jj]),c['candidate_id']+f'/{f}/fit_scope');mm=compute(o['observed'][mask],o['predicted'][mask],task)
   for k in METRICS[task]:check(equal(row[k],mm[k]),c['candidate_id']+f'/{f}/independent_'+k)
   sc=audits[f]['scaler'];check((sc['used'] and sc['n_samples_seen']==len(ii) and sc['mean_matches_fit_only']) if c['model'] in ['Ridge','SVR','LogisticRegression'] else not sc['used'],c['candidate_id']+f'/{f}/fit_only_preprocessing')
  j=json.loads((out/'summary.json').read_text());key='MAE' if task=='regression' else 'AP';check(abs(np.mean([row[key] for row in met])-j['mean'])<1e-12,c['candidate_id']+'/mean_unweighted');rows.append(j);access=json.loads((out/'access_log.json').read_text());check(access['all_allowed'] and all(q['allowed'] for q in access['events']),c['candidate_id']+'/training_only_access')
 check(choose(rows,task)==selection['selection'][task],task+'/independent_tie_selection');yy=read_csv(root/'sealed'/name/'labels.csv').set_index('compound_id');winners=summary['random_results'][task]['models']
 for m in winners:
  cid=m['candidate']['candidate_id'];p=read_csv(R/m['predictions_file']);check(set(p.compound_id)==set(te.compound_id) and p.compound_id.is_unique,cid+'/random_test_exact_ids');check(np.array_equal(p.response.to_numpy(dtype=float),yy.loc[p.compound_id,'response'].to_numpy(dtype=float)),cid+'/random_label_join');mm=compute(p.response.to_numpy(dtype=float),p.predicted.to_numpy(dtype=float),task)
  for k in METRICS[task]:check(equal(m['metrics'][k],mm[k]),cid+'/random_holdout_independent_'+k)
  check(m['evaluation_count']==1 and sha(R/m['predictions_file'])==m['SHA256'],cid+'/one_evaluation_file')
check(fits==selection['actual_CV_fits']==summary['CV_fits'],'random/complete_CV_fit_count');check(selection['locked_utc']<pre['locked_utc']<receipt['completed_utc'] and sha(root/'locks/selection.json')==pre['selection_SHA256'],'random/lock_order');record=json.loads((root/'all_predictions_before_labels.json').read_text());access=[x for x in receipt['holdout_access_events'] if x['phase']=='PARSE_RANDOM_LABELS_AFTER_ALL_PREDICTIONS'];check(len(access)>0 and all(e['utc']>record['saved_utc'] for e in access),'random/all_predictions_saved_before_label_parse');check(all(x['saved_utc']<record['saved_utc'] and sha(R/x['prediction_file'])==x['SHA256'] for x in receipt['records']),'random/predictions_before_labels_files');check(receipt['fit_calls']==receipt['primary_test_predict_calls']==summary['primary_final_refits']==summary['primary_holdout_predictions']==0,'random/primary_model_not_changed_or_predicted')
events=[json.loads(x) for x in (root/'models/final_fit_events.jsonl').read_text().splitlines()];check([e['event'] for e in events]==['fit_started','fit_completed']*pre['random_final_refits'],'random/refit_actual_events');check(receipt['logical_evaluations']==pre['random_final_refits']==len(receipt['records']),'random/deduplicated_roles_evaluations');atomic_json(R/'provenance/random_verification.json',{'status':'PASS','checks':len(checks),'tests':checks,'random_CV_fits':fits,'random_final_refits':pre['random_final_refits'],'primary_refits_or_predictions':0});print(json.dumps({'status':'PASS','checks':len(checks),'random_CV_fits':fits,'random_final_refits':pre['random_final_refits']}))
