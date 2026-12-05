"""Independent RDKit/NumPy checks of AD, group bootstrap, reliability and interpretation."""
import json,collections,sys
import numpy as np,pandas as pd,joblib
from rdkit import DataStructs
from threadpoolctl import threadpool_limits
from cutils import *
from independent_metrics import compute,equal
checks=[]
def check(ok,label):
 checks.append({'test':label,'status':'PASS' if bool(ok) else 'FAIL'})
 if not ok:atomic_json(R/('provenance/no_fit_verification.json' if '--no-fit' in sys.argv else 'provenance/diagnostic_verification.json'),{'status':'FAIL','tests':checks});raise AssertionError(label)
def independent(y,p,task):
 if len(y)==0:return {k:None for k in METRICS[task]}
 m=compute(y,p,task)
 if task=='classification' and len(np.unique(y))<2:
  for k in ['AP','ROC_AUC','balanced_accuracy']:m[k]=None
 return m
def number(v):return None if v=='' or v is None else float(v)
def percentile(values,p):
 a=np.sort(values);pos=(len(a)-1)*p/100;i=int(np.floor(pos));j=min(i+1,len(a)-1);return float(a[i]+(pos-i)*(a[j]-a[i]))
def vectors(x):
 result=[]
 for row in x:
  v=DataStructs.ExplicitBitVect(2048);v.SetBitsFromList(np.flatnonzero(row).tolist());result.append(v)
 return result
ad=json.loads((R/'03C_AD_Summary.json').read_text());un=json.loads((R/'03C_Uncertainty_Summary.json').read_text());primary=json.loads((R/'diagnostic_inputs/03B_Holdout_Metrics.json').read_text());pre=json.loads((R/'diagnostic_inputs/03B_Pre_Test_Lock.json').read_text())
with threadpool_limits(limits=2):
 for task,cids in [('regression',['reg_15','reg_01']),('classification',['cla_15','cla_01'])]:
  d=load_training(task);name=d['name'];a=np.load(R/'diagnostic_inputs'/f'{name}_test_features.npz',allow_pickle=False);tid=a['compound_ids'].astype(str);tg=a['group_ids'].astype(str);ref=vectors(d['X']);qry=vectors(a['X']);check(np.all(d['X'].sum(1)>0) and np.all(a['X'].sum(1)>0),name+'/no_zero_union_pair_silently_one');tr=read_csv(R/'diagnostics/AD'/f'{name}_train_nearest.csv').set_index('compound_id').loc[d['ids']];vals=[]
  for i,v in enumerate(ref):
   sims=np.asarray(DataStructs.BulkTanimotoSimilarity(v,ref));sims[d['groups']==d['groups'][i]]=-np.inf;best=float(sims.max());ix=min(np.flatnonzero(sims==best),key=lambda k:d['ids'][k]);vals.append(best);check(abs(best-float(tr.iloc[i].Tanimoto))<1e-12 and tr.iloc[i].nearest_compound_id==d['ids'][ix],name+'/RDKit_all_train_nearest/'+str(i))
  threshold=pre['training_derived_rules'][task]['AD_threshold']['value'];check(abs(percentile(vals,5)-threshold)<1e-12 and ad['tasks'][task]['threshold']==threshold,name+'/frozen_AD_threshold');te=read_csv(R/'diagnostics/AD'/f'{name}_test_nearest.csv').set_index('compound_id').loc[tid];tv=[]
  for i,v in enumerate(qry):
   sims=np.asarray(DataStructs.BulkTanimotoSimilarity(v,ref));best=float(sims.max());ix=min(np.flatnonzero(sims==best),key=lambda k:d['ids'][k]);tv.append(best);check(abs(best-float(te.iloc[i].max_Tanimoto))<1e-12 and te.iloc[i].nearest_train_compound_id==d['ids'][ix],name+'/RDKit_all_test_nearest/'+str(i))
  tv=np.asarray(tv);check(np.array_equal(te.within_AD.to_numpy(dtype=bool),tv>=threshold),name+'/AD_boundary_operator');frames=[]
  for cid in cids:
   j=read_csv(R/'diagnostics/AD'/f'{cid}_joined.csv');source=read_csv(R/'diagnostic_inputs/predictions'/f'{cid}_holdout_evaluated.csv').set_index('compound_id').loc[tid];check(np.array_equal(j.compound_id.to_numpy(),tid) and np.array_equal(j.group_id.to_numpy(),tg) and np.array_equal(j.predicted.to_numpy(),source.predicted.to_numpy()) and np.array_equal(j.response.to_numpy(),source.response.to_numpy()),cid+'/saved_prediction_exact_join');frames.append(j)
   for scope,mask in [('full',np.ones(len(tid),dtype=bool)),('within',tv>=threshold),('outside',tv<threshold)]:
    m=independent(j.response.to_numpy()[mask],j.predicted.to_numpy()[mask],task);saved=ad['tasks'][task]['models'][cid][scope];check(saved['n']==int(mask.sum()) and saved['groups']==len(set(tg[mask])),cid+'/'+scope+'/AD_counts')
    for k in METRICS[task]:check(equal(saved['metrics'][k],m[k]),cid+'/'+scope+'/independent_'+k)
   full=next(x for x in primary['results'][task]['models'] if x['candidate_id']==cid)['metrics']
   for k in METRICS[task]:check(equal(full[k],ad['tasks'][task]['models'][cid]['full']['metrics'][k]),cid+'/headline_unchanged/'+k)
  winner,dummy=frames;groups=np.array(sorted(set(tg)));draws=np.load(R/'diagnostics/uncertainty'/f'{name}_group_draws.npz',allow_pickle=False);expected=np.random.default_rng(42).integers(0,len(groups),size=(1000,len(groups)));check(np.array_equal(draws['group_ids'],groups) and np.array_equal(draws['draw_indices'],expected),name+'/exact1000_sorted_group_draws');tab=read_csv(R/'diagnostics/uncertainty'/f'{name}_bootstrap_attempts.csv');check(len(tab)==1000,name+'/bootstrap_attempt_count');parts=[np.flatnonzero(tg==g) for g in groups];values={who:{k:[] for k in METRICS[task]} for who in ['winner','dummy','difference']};y=winner.response.to_numpy(dtype=float)
  for it,draw in enumerate(expected):
   ix=np.concatenate([parts[k] for k in draw]);row=tab.iloc[it];check(int(row.n_rows_with_multiplicity)==len(ix) and int(row.unique_drawn_groups)==len(set(draw)),name+'/multiplicity/'+str(it));mm=[independent(y[ix],f.predicted.to_numpy(dtype=float)[ix],task) for f in frames]
   for k in METRICS[task]:
    delta=mm[0][k]-mm[1][k] if mm[0][k] is not None and mm[1][k] is not None else None
    for who,val in [('winner',mm[0][k]),('dummy',mm[1][k]),('difference',delta)]:
     check(equal(number(row[who+'_'+k]),val),name+'/bootstrap/'+str(it)+'/'+who+'_'+k)
     if val is not None:values[who][k].append(val)
  for who in values:
   for k,vs in values[who].items():
    ci=un['tasks'][task]['intervals'][who][k];check(ci['valid']==len(vs) and ci['invalid']==1000-len(vs),name+'/'+who+'/'+k+'/valid_invalid_counts')
    for key,pct in [('percentile_2_5',2.5),('median',50),('percentile_97_5',97.5)]:check(equal(ci[key],percentile(vs,pct) if vs else None),name+'/'+who+'/'+k+'/'+key)
  if task=='regression':
   band=pre['training_derived_rules'][task]['descriptive_error_band']['value'];b=read_csv(R/'diagnostics/uncertainty/CYP3A4_error_band.csv');o=read_csv(R/'diagnostic_inputs/reg_15_OOF.csv');check(abs(percentile(abs(o.observed.to_numpy()-o.predicted.to_numpy()),95)-band)<1e-12,'CYP/training_only_band');covered=np.abs(b.response.to_numpy()-b.predicted.to_numpy())<=band;check(np.array_equal(covered,b.covered.to_numpy(dtype=bool)) and np.allclose(b.upper-b.lower,2*band,atol=1e-14,rtol=0),'CYP/band_rows_and_width')
   for label,mask in [('full',np.ones(len(b),dtype=bool)),('within',b.within_AD.to_numpy(dtype=bool)),('outside',~b.within_AD.to_numpy(dtype=bool))]:
    s=un['descriptive_band']['coverage'][label];check(s['n']==int(mask.sum()) and s['covered']==int(covered[mask].sum()) and equal(s['fraction'],float(covered[mask].mean()) if mask.any() else None),'CYP/band_coverage/'+label)
  else:
   bins=read_csv(R/'diagnostics/uncertainty/hERG_reliability.csv');check(len(bins)==40,'hERG/reliability40bins')
   for scope in ['OOF','holdout']:
    for cid in cids:
     p=read_csv(R/'diagnostic_inputs'/f'{cid}_OOF.csv') if scope=='OOF' else read_csv(R/'diagnostic_inputs/predictions'/f'{cid}_holdout_evaluated.csv');yy=p['observed' if scope=='OOF' else 'response'].to_numpy(dtype=float);ss=p.predicted.to_numpy(dtype=float)
     for i in range(10):
      mask=(ss>=i/10)&((ss<(i+1)/10) if i<9 else ss<=1);row=bins[(bins.scope==scope)&(bins.candidate_id==cid)&(bins.bin==i)].iloc[0];check(int(row.n)==int(mask.sum()) and equal(number(row.mean_score),float(ss[mask].mean()) if mask.any() else None) and equal(number(row.fraction_positive),float(yy[mask].mean()) if mask.any() else None),f'hERG/{scope}/{cid}/bin{i}')
     check(equal(un['reliability']['results'][scope][cid]['Brier'],float(np.mean((ss-yy)**2))),f'hERG/{scope}/{cid}/independent_Brier')
  if '--no-fit' in sys.argv:continue
  # Two checked features per fold; manual permutations and NumPy scoring independent of sklearn's kernel.
  for fold in range(5):
   p=R/'interpretation'/task/f'fold_{fold}';j=json.loads((p/'fold_fit_checkpoint.json').read_text());check(j['OOF_max_abs_difference']<=1e-8,f'{task}/PI/{fold}/OOF_exact_tolerance');check(sha(p/'fold_model.joblib')==j['model_SHA256'],f'{task}/PI/{fold}/trusted_diagnostic_model_hash');model=joblib.load(p/'fold_model.joblib');lookup={s:i for i,s in enumerate(d['ids'])};ix=np.array([lookup[s] for s in j['validation_ids']]);x=view(d,j['candidate']['representation'])[ix];yy=d['y'][ix];nfeatures=x.shape[1];chunks=[np.load(p/f'chunk_{k:02d}.npz',allow_pickle=False) for k in range((nfeatures+127)//128)];raw=np.concatenate([c['raw_scorer_values'] for c in chunks]);imp=np.concatenate([c['importance'] for c in chunks]);check(np.array_equal(np.concatenate([c['feature_indices'] for c in chunks]),np.arange(nfeatures)) and raw.shape==(nfeatures,5),f'{task}/PI/{fold}/all_features_five_repeats');check(np.allclose(j['baseline_scorer']-raw,imp,rtol=0,atol=1e-15),f'{task}/PI/{fold}/importance_sign');seed=int(np.random.RandomState(42).randint(np.iinfo(np.int32).max+1));columns=sorted({0,int(np.argmax(imp.mean(1)))})
   for col in columns:
    xp=x.copy();shuffle=np.arange(len(x));rng=np.random.RandomState(seed)
    for repeat in range(5):
     rng.shuffle(shuffle);xp[:,col]=xp[shuffle,col];pred,_=scores(model,xp,task);mm=compute(yy,pred,task);score=-mm['MAE'] if task=='regression' else mm['AP'];check(abs(score-raw[col,repeat])<=1e-8,f'{task}/PI/{fold}/manual_column{col}/repeat{repeat}')
  table=read_csv(R/'interpretation'/f'{task}_importance.csv');full=np.load(R/'interpretation'/f'{task}_all_importances.npz',allow_pickle=False)['importance'];mean=full.mean(2).mean(0);sd=full.mean(2).std(0);order=sorted(range(len(mean)),key=lambda i:(-mean[i],i));check(table.feature_index.tolist()==order and np.allclose(table.mean_importance.to_numpy(dtype=float),mean[order],atol=1e-14,rtol=0) and np.allclose(table.SD_across_fold_means_ddof0.to_numpy(dtype=float),sd[order],atol=1e-14,rtol=0),task+'/PI/unweighted_aggregate_and_tie_index')
atomic_json(R/('provenance/no_fit_verification.json' if '--no-fit' in sys.argv else 'provenance/diagnostic_verification.json'),{'status':'PASS','scope':'AD_BOOTSTRAP_BAND_RELIABILITY_ONLY' if '--no-fit' in sys.argv else 'AD_BOOTSTRAP_BAND_RELIABILITY_PI','checks':len(checks),'tests':checks,'no_primary_fit_or_predict':True,'independent_algorithms':'RDKit BulkTanimoto vs float32dot; NumPy metric formulas; hand linear percentile'+('' if '--no-fit' in sys.argv else '; manual PI permutation/scoring')});print(json.dumps({'status':'PASS','checks':len(checks)}))
