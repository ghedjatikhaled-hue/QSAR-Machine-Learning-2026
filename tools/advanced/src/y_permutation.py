"""Full fixed grid for a single row-label permutation; no primary test reads."""
import sys,json,time,warnings,resource,hashlib
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
from sklearn.exceptions import ConvergenceWarning
from cutils import *
task=sys.argv[1];iteration=int(sys.argv[2]);out=R/'y'/task/f'permutation_{iteration:02d}';out.mkdir(parents=True,exist_ok=True)
events=gate('Y/'+task,['src','config','training_inputs','y','environment','provenance/Y_input_freeze.json'])
freeze=json.loads((R/'provenance/Y_input_freeze.json').read_text())
for x in freeze['files']:assert sha(R/x['path'])==x['SHA256'],x['path']
base_fingerprint=sha(R/'provenance/Y_input_freeze.json');data=load_training(task);rng=np.random.default_rng(42)
for _ in range(iteration):idx=rng.permutation(len(data['ids']))
plan=json.loads((R/'config/03C_Local_Preflight.json').read_text())['tasks'][task]['permutation_index_plan'][iteration-1]
index_hash=hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest();assert index_hash==plan['permutation_index_sha256_le_i8']
y=data['y'][idx];assert np.array_equal(np.sort(y),np.sort(data['y']));fingerprint=base_fingerprint+':'+index_hash
perm=out/'permutation.npz'
if not perm.exists():np.savez_compressed(perm,indices=idx.astype('<i8'),compound_ids=data['ids'],source_label_compound_ids=data['ids'][idx],permuted_y=y)
else:
 a=np.load(perm,allow_pickle=False);assert np.array_equal(a['indices'],idx) and np.array_equal(a['permuted_y'],y)
lookup={s:i for i,s in enumerate(data['ids'])};cv=data['cv'];folds=[]
for f in range(5):
 ii=np.array([lookup[s] for s in cv[(cv.fold==f)&(cv.role=='fit')].compound_id]);jj=np.array([lookup[s] for s in cv[(cv.fold==f)&(cv.role=='validation')].compound_id]);assert not set(data['groups'][ii])&set(data['groups'][jj]);assert len(np.unique(y[ii]))>1 and len(np.unique(y[jj]))>1;folds.append((ii,jj))
rows=[];new_fits=0;skips=0
for c in [c for c in grid() if c['task']==task]:
 d=out/c['candidate_id'];d.mkdir(exist_ok=True)
 if check_checkpoint(d,fingerprint,c):
  rows.append(json.loads((d/'summary.json').read_text()));skips+=1;continue
 if (d/'fit_events.jsonl').exists():raise RuntimeError('Incomplete prior candidate retained; explicit recovery required, no silent repeat')
 metrows=[];audits=[];pred=np.full(len(y),np.nan);foldvec=np.full(len(y),-1);means=np.full(len(y),np.nan);start=time.monotonic()
 try:
  x=view(data,c['representation'])
  with threadpool_limits(limits=2):
   for f,(ii,jj) in enumerate(folds):
    begin=time.monotonic();cpu=time.process_time();m=estimator(c)
    with (d/'fit_events.jsonl').open('a') as h:h.write(json.dumps({'event':'fit_started','utc':utc(),'fold':f,'task':task,'iteration':iteration,'candidate':c['candidate_id']})+'\n')
    with warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always');m.fit(x[ii],y[ii]);p,mapping=scores(m,x[jj],task)
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):raise RuntimeError('Convergence warning')
    met=primary_metrics(y[jj],p,task);key='MAE' if task=='regression' else 'AP';assert met[key] is not None and np.isfinite(met[key]);pred[jj]=p;foldvec[jj]=f;means[jj]=y[ii].mean();new_fits+=1
    metrows.append({'fold':f,'fit_n':len(ii),'validation_n':len(jj),'fold_fit_y_mean':float(y[ii].mean()),**met})
    audits.append({'fold':f,'fit_ids_order_SHA256':hash_ids(data['ids'][ii]),'validation_ids_order_SHA256':hash_ids(data['ids'][jj]),'membership_file':str((R/'training_inputs'/data['name']/'cv.csv').relative_to(R)),'membership_SHA256':sha(R/'training_inputs'/data['name']/'cv.csv'),'scaler':scaler_proof(m,x[ii]),'probability_mapping':mapping,'wall_seconds':time.monotonic()-begin,'CPU_process_seconds':time.process_time()-cpu,'peak_RSS_process_to_date_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'warnings':[{'category':w.category.__name__,'message':str(w.message)} for w in caught],'threadpools':threadpool_info()})
    atomic_json(d/'fold_metrics.json',metrows);atomic_json(d/'fit_audit.json',audits)
    with (d/'fit_events.jsonl').open('a') as h:h.write(json.dumps({'event':'fit_completed','utc':utc(),'fold':f})+'\n')
  assert np.isfinite(pred).all() and (foldvec>=0).all();np.savez_compressed(d/'OOF.npz',compound_ids=data['ids'],group_ids=data['groups'],observed=y,predicted=pred,fold=foldvec,fold_fit_y_mean=means)
  summaries={k:{'mean':float(np.mean(vals)) if vals else None,'std_ddof0':float(np.std(vals)) if vals else None,'n_defined':len(vals)} for k in METRICS[task] for vals in [[m[k] for m in metrows if m[k] is not None]]}
  row={'candidate':c,'status':'COMPLETED','task':task,'iteration':iteration,'CV_fits':5,'mean':summaries[key]['mean'],'fold_summary':summaries,'pooled_OOF':primary_metrics(y,pred,task),'wall_seconds':time.monotonic()-start};atomic_json(d/'summary.json',row);checkpoint(d,fingerprint,c);rows.append(row)
  print(json.dumps({'task':task,'permutation':iteration,'candidate':c['candidate_id'],'fits':5,'wall':row['wall_seconds']}),flush=True)
 except Exception as e:
  atomic_json(d/'FAILED.json',{'status':'FAILED','utc':utc(),'error_type':type(e).__name__,'error':str(e),'completed_folds':len(metrows)});raise
chosen=choose(rows,task);atomic_json(out/'selection.json',{'status':'COMPLETED','task':task,'iteration':iteration,'permutation_SHA256':index_hash,'selection':chosen,'candidates':len(rows),'total_verified_fits':len(rows)*5,'new_fits_this_invocation':new_fits,'verified_skips':skips,'no_primary_test_reads':True});atomic_json(out/'access_log.json',{'phase':'Y','all_allowed':all(x['allowed'] for x in events),'events':events});print(json.dumps({'task':task,'iteration':iteration,'done':True,'new_fits':new_fits,'skips':skips}),flush=True)
