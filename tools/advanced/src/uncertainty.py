"""Exactly1000 paired group bootstrap attempts and fixed error-band/reliability diagnostics."""
import json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from cutils import *
out=R/'diagnostics/uncertainty';out.mkdir(parents=True,exist_ok=True);result={'status':'COMPLETED','bootstrap_attempts_per_task':1000,'seed':42,'group_order':'lexicographic group_id','paired_difference':'winner minus Dummy; negative favors winner for MAE/RMSE/Brier; positive favors winner for all other metrics','interval':'percentile2.5/97.5, NumPy linear, valid attempts only with valid/invalid counts; no redraw','scope':'descriptive conditional on locked models and observed test scaffold groups; not training uncertainty or significance','primary_fit_or_predict_calls':0,'tasks':{}}
with threadpool_limits(limits=2):
 for task,cids in [('regression',['reg_15','reg_01']),('classification',['cla_15','cla_01'])]:
  frames=[read_csv(R/'diagnostics/AD'/f'{cid}_joined.csv') for cid in cids];a,b=frames;assert np.array_equal(a.compound_id,b.compound_id) and np.array_equal(a.response,b.response);groups=np.array(sorted(set(a.group_id)));parts=[np.flatnonzero(a.group_id.to_numpy()==g) for g in groups];rng=np.random.default_rng(42);draws=rng.integers(0,len(groups),size=(1000,len(groups)));np.savez_compressed(out/f'{dataset(task)}_group_draws.npz',group_ids=groups,draw_indices=draws)
  y=a.response.to_numpy(dtype=float);pred=[x.predicted.to_numpy(dtype=float) for x in frames];rows=[]
  for attempt,draw in enumerate(draws):
   ii=np.concatenate([parts[j] for j in draw]);ms=[metrics(y[ii],p[ii],task) for p in pred];row={'attempt':attempt+1,'n_rows_with_multiplicity':len(ii),'unique_drawn_groups':len(set(draw)),'class_counts_JSON':canonical({str(k):int((y[ii]==k).sum()) for k in [0,1]}) if task=='classification' else '', 'winner_undefined_JSON':canonical(ms[0]['undefined_reasons']),'dummy_undefined_JSON':canonical(ms[1]['undefined_reasons'])}
   for k in METRICS[task]:
    row['winner_'+k]=ms[0][k];row['dummy_'+k]=ms[1][k];row['difference_'+k]=float(ms[0][k]-ms[1][k]) if ms[0][k] is not None and ms[1][k] is not None else None
   rows.append(row)
  pd.DataFrame(rows).to_csv(out/f'{dataset(task)}_bootstrap_attempts.csv',index=False,float_format='%.17g');summary={}
  for who in ['winner','dummy','difference']:
   summary[who]={}
   for k in METRICS[task]:
    values=[r[who+'_'+k] for r in rows if r[who+'_'+k] is not None];summary[who][k]={'valid':len(values),'invalid':1000-len(values),'percentile_2_5':float(np.percentile(values,2.5,method='linear')) if values else None,'median':float(np.median(values)) if values else None,'percentile_97_5':float(np.percentile(values,97.5,method='linear')) if values else None,'undefined_reason':'no valid draws' if not values else None}
  result['tasks'][task]={'n_groups':len(groups),'n_original':len(y),'attempts':1000,'draws_SHA256':sha(out/f'{dataset(task)}_group_draws.npz'),'original_full_test':{cid:metrics(y,p,task) for cid,p in zip(cids,pred)},'intervals':summary,'bootstrap_n_min':min(r['n_rows_with_multiplicity'] for r in rows),'bootstrap_n_max':max(r['n_rows_with_multiplicity'] for r in rows)}
  if task=='regression':
   oof=read_csv(R/'diagnostic_inputs/reg_15_OOF.csv');recomputed_band=float(np.percentile(abs(oof.observed.to_numpy()-oof.predicted.to_numpy()),95,method='linear'));band=json.loads((R/'diagnostic_inputs/03B_Pre_Test_Lock.json').read_text())['training_derived_rules']['regression']['descriptive_error_band']['value'];assert band==0.9437311789601975 and abs(recomputed_band-band)<1e-12
   d=a.copy();d['lower']=pred[0]-band;d['upper']=pred[0]+band;d['covered']=(y>=d.lower.to_numpy())&(y<=d.upper.to_numpy());d.to_csv(out/'CYP3A4_error_band.csv',index=False,float_format='%.17g');result['descriptive_band']={'half_width':band,'full_width':2*band,'source':'P95 absolute training OOF residual; frozen03B','guaranteed_conformal_coverage':False,'coverage':{label:{'n':int(mask.sum()),'covered':int(d.covered.to_numpy()[mask].sum()),'fraction':float(d.covered.to_numpy()[mask].mean()) if mask.any() else None} for label,mask in [('full',np.ones(len(d),dtype=bool)),('within',d.within_AD.to_numpy(dtype=bool)),('outside',~d.within_AD.to_numpy(dtype=bool))]}}
  else:
   bins=[];cal={}
   for scope in ['OOF','holdout']:
    cal[scope]={}
    for cid in cids:
     p=read_csv(R/'diagnostic_inputs'/f'{cid}_OOF.csv') if scope=='OOF' else read_csv(R/'diagnostic_inputs/predictions'/f'{cid}_holdout_evaluated.csv');yy=p['observed' if scope=='OOF' else 'response'].to_numpy(dtype=float);ss=p.predicted.to_numpy(dtype=float);bi=np.minimum((ss*10).astype(int),9);cal[scope][cid]={'Brier':float(np.mean((ss-yy)**2)),'n':len(yy),'calibrated':False}
     for i in range(10):
      mask=bi==i;bins.append({'scope':scope,'candidate_id':cid,'bin':i,'left':i/10,'right':(i+1)/10,'right_inclusive':i==9,'n':int(mask.sum()),'mean_score':float(ss[mask].mean()) if mask.any() else None,'fraction_positive':float(yy[mask].mean()) if mask.any() else None,'positive_n':int(yy[mask].sum()) if mask.any() else 0})
   pd.DataFrame(bins).to_csv(out/'hERG_reliability.csv',index=False,float_format='%.17g');result['reliability']={'bins':'10 equal width; [left,right), last includes1; empty bins null','results':cal,'negative_result':'Holdout selected Brier worse than Dummy; no calibration or threshold change','ranking_vs_calibration':'AP/AUC ranking does not establish calibrated class probabilities'}
atomic_json(R/'03C_Uncertainty_Summary.json',result);print(json.dumps({'status':result['status'],'attempts':{k:v['attempts'] for k,v in result['tasks'].items()},'band':result['descriptive_band']}))
