"""Original full grid, independent educational training and equivalence CV membership."""
import sys,time,json,warnings
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning
from random_utils import *
cid=sys.argv[1];c=next(x for x in grid() if x['candidate_id']==cid);out=R/'random/cv'/cid;out.mkdir(parents=True,exist_ok=True);events=random_guard('RANDOM_CV');fingerprint=random_freeze()
if check_checkpoint(out,fingerprint,c):print('SKIP_VERIFIED_RANDOM_CHECKPOINT');sys.exit(0)
assert not (out/'fit_events.jsonl').exists(),'Incomplete prior random candidate retained';d=random_training(c['task']);x=view(d,c['representation']);lookup={s:i for i,s in enumerate(d['ids'])};cv=d['cv'];folds=sorted(cv.fold.unique());allpred=np.full(len(x),np.nan);fv=np.full(len(x),-1);means=np.full(len(x),np.nan);rows=[];audits=[]
with threadpool_limits(limits=2):
 for f in folds:
  ii=np.array([lookup[s] for s in cv[(cv.fold==f)&(cv.role=='fit')].compound_id]);jj=np.array([lookup[s] for s in cv[(cv.fold==f)&(cv.role=='validation')].compound_id]);assert not set(d['groups'][ii])&set(d['groups'][jj]);m=estimator(c);start=time.monotonic()
  with (out/'fit_events.jsonl').open('a') as h:h.write(json.dumps({'event':'fit_started','fold':int(f),'utc':utc()})+'\n')
  with warnings.catch_warnings(record=True) as ws:
   warnings.simplefilter('always');m.fit(x[ii],d['y'][ii]);p,mapping=scores(m,x[jj],c['task'])
  assert not any(issubclass(w.category,ConvergenceWarning) for w in ws);met=primary_metrics(d['y'][jj],p,c['task']);key='MAE' if c['task']=='regression' else 'AP';assert met[key] is not None;allpred[jj]=p;fv[jj]=f;means[jj]=d['y'][ii].mean();rows.append({'fold':int(f),'fit_n':len(ii),'validation_n':len(jj),'wall_seconds':time.monotonic()-start,**met});audits.append({'fold':int(f),'fit_ids':d['ids'][ii].tolist(),'validation_ids':d['ids'][jj].tolist(),'scaler':scaler_proof(m,x[ii]),'probability_mapping':mapping,'warnings':[str(w.message) for w in ws]});atomic_json(out/'fold_metrics.json',rows);atomic_json(out/'fit_audit.json',audits)
  with (out/'fit_events.jsonl').open('a') as h:h.write(json.dumps({'event':'fit_completed','fold':int(f),'utc':utc()})+'\n')
assert np.isfinite(allpred).all();np.savez_compressed(out/'OOF.npz',compound_ids=d['ids'],group_ids=d['groups'],observed=d['y'],predicted=allpred,fold=fv,fold_fit_y_mean=means);summaries={k:{'mean':float(np.mean(v)) if v else None,'std_ddof0':float(np.std(v)) if v else None,'n_defined':len(v)} for k in METRICS[c['task']] for v in [[r[k] for r in rows if r[k] is not None]]};row={'candidate':c,'status':'COMPLETED','CV_fits':len(folds),'mean':summaries[key]['mean'],'fold_summary':summaries,'pooled_OOF':primary_metrics(d['y'],allpred,c['task'])};atomic_json(out/'summary.json',row);atomic_json(out/'access_log.json',{'all_allowed':all(x['allowed'] for x in events),'events':events,'random_test_read':False});checkpoint(out,fingerprint,c);print(json.dumps({'candidate':cid,'CV_fits':len(folds),'mean':row['mean']}),flush=True)
