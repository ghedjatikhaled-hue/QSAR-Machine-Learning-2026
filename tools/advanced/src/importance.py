"""Fold-only refits and all-feature permutation importance in bounded128-feature chunks."""
import sys,json,pathlib,time,warnings,importlib.util
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from sklearn.inspection._permutation_importance import _calculate_permutation_scores
from sklearn.metrics import get_scorer
from cutils import *
task=sys.argv[1];fold=int(sys.argv[2]);mode=sys.argv[3];out=R/'interpretation'/task/f'fold_{fold}';out.mkdir(parents=True,exist_ok=True)
events=gate('IMPORTANCE',['src','config','training_inputs','interpretation','environment','provenance/importance_input_freeze.json'])
freeze=json.loads((R/'provenance/importance_input_freeze.json').read_text())
for f in freeze['files']:assert sha(R/f['path'])==f['SHA256']
fingerprint=sha(R/'provenance/importance_input_freeze.json');data=load_training(task);c=json.loads((R/'config/training_cv_reference.json').read_text())[task]['winner'];x=view(data,c['representation']);lookup={s:i for i,s in enumerate(data['ids'])};cv=data['cv'];ii=np.array([lookup[s] for s in cv[(cv.fold==fold)&(cv.role=='fit')].compound_id]);jj=np.array([lookup[s] for s in cv[(cv.fold==fold)&(cv.role=='validation')].compound_id]);assert not set(data['groups'][ii])&set(data['groups'][jj]);fitcheck=out/'fold_fit_checkpoint.json'
with threadpool_limits(limits=2):
 if mode=='fit':
  if fitcheck.exists():
   j=json.loads(fitcheck.read_text());assert j['fingerprint']==fingerprint and sha(out/'fold_model.joblib')==j['model_SHA256'];print('SKIP_VERIFIED_FOLD_FIT');sys.exit(0)
  assert not (out/'fit_started.json').exists(),'incomplete prior fit must be preserved and investigated';atomic_json(out/'fit_started.json',{'utc':utc(),'purpose':'interpretation-only fold copy, not final primary refit','candidate':c,'fold':fold});m=estimator(c)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');m.fit(x[ii],data['y'][ii]);p,mapping=scores(m,x[jj],task)
  assert not caught,'unexpected fit warning';reference=read_csv(R/'interpretation/reference'/f"{c['candidate_id']}_OOF.csv").set_index('compound_id').loc[data['ids'][jj]];assert np.array_equal(reference.observed.to_numpy(dtype=float),data['y'][jj]);diff=float(np.max(np.abs(reference.predicted.to_numpy(dtype=float)-p)));assert diff<=1e-8,'Fold OOF mismatch'
  np.savez_compressed(out/'baseline_validation.npz',compound_ids=data['ids'][jj],group_ids=data['groups'][jj],observed=data['y'][jj],predicted=p);joblib.dump(m,out/'fold_model.joblib',compress=3)
  score=get_scorer('neg_mean_absolute_error' if task=='regression' else 'average_precision')(m,x[jj],data['y'][jj]);atomic_json(fitcheck,{'fingerprint':fingerprint,'model_SHA256':sha(out/'fold_model.joblib'),'candidate':c,'fold':fold,'fit_ids':data['ids'][ii].tolist(),'validation_ids':data['ids'][jj].tolist(),'fit_group_ids':sorted(set(data['groups'][ii])),'validation_group_ids':sorted(set(data['groups'][jj])),'baseline_scorer':float(score),'OOF_max_abs_difference':diff,'OOF_reference_SHA256':sha(R/'interpretation/reference'/f"{c['candidate_id']}_OOF.csv"),'new_fits':1,'primary_final_refits':0,'primary_holdout_predictions':0,'scaler':scaler_proof(m,x[ii]),'probability_mapping':mapping,'utc':utc()})
 elif mode=='chunk':
  j=json.loads(fitcheck.read_text());assert j['fingerprint']==fingerprint and sha(out/'fold_model.joblib')==j['model_SHA256'];chunk=int(sys.argv[4]);start=chunk*128;end=min(start+128,x.shape[1]);assert start<end;dest=out/f'chunk_{chunk:02d}.npz';check=out/f'chunk_{chunk:02d}_checkpoint.json'
  if check.exists():
   k=json.loads(check.read_text());assert k['fingerprint']==fingerprint and k['model_SHA256']==j['model_SHA256'] and k['SHA256']==sha(dest);print('SKIP_VERIFIED_CHUNK');sys.exit(0)
  assert not dest.exists(),'uncheckpointed chunk retained; investigate';m=joblib.load(out/'fold_model.joblib');scorer=get_scorer('neg_mean_absolute_error' if task=='regression' else 'average_precision');seed=int(np.random.RandomState(42).randint(np.iinfo(np.int32).max+1));raw=[]
  for col in range(start,end):
   raw.append(_calculate_permutation_scores(m,x[jj],data['y'][jj],None,col,seed,5,scorer,len(jj)))
  raw=np.asarray(raw);imp=j['baseline_scorer']-raw;np.savez_compressed(dest,feature_indices=np.arange(start,end),raw_scorer_values=raw,importance=imp,baseline_scorer=j['baseline_scorer'],random_seed=seed);atomic_json(check,{'fingerprint':fingerprint,'model_SHA256':j['model_SHA256'],'SHA256':sha(dest),'features':[start,end],'repeats':5,'seed':42,'sklearn_per_feature_seed':seed,'sign':'increase MAE / drop AP','all_five_scores_calculated_per_feature':True,'new_fits':0,'utc':utc()})
 else:raise ValueError(mode)
access_file=out/f'access_{mode}_{sys.argv[4] if len(sys.argv)>4 else 0}.json'
atomic_json(access_file,{'events':events,'all_allowed':all(e['allowed'] for e in events),'primary_holdout_access':False})
print(json.dumps({'task':task,'fold':fold,'mode':mode,'status':'COMPLETED'}),flush=True)
