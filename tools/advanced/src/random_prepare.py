"""Frozen equivalence-only educational split, full-feature reuse, historical exclusion audit."""
import json,hashlib
import numpy as np,pandas as pd
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,StratifiedGroupKFold
from cutils import *
root=R/'random'
assert not (root/'split_preflight.json').exists(),'Random split already frozen'
for folder in ['train_inputs','sealed','models','locks','cv']:(root/folder).mkdir(parents=True,exist_ok=True)
result={'status':'PASS_BEFORE_RANDOM_FIT','purpose':'Separate exploratory educational comparison after primary holdout was known; not independent confirmation or model replacement','tasks':{}}
history=json.loads((root/'inputs/historical_exclusion_keys.json').read_text());heq={v['keys'][0] for v in history['keys']};hsc={s for v in history['keys'] for s in v['keys'][1]};assert history['historical_rows']==1500
for task in ['regression','classification']:
 expected_clean=json.loads((R/'config/03A_Protocol_Frozen.json').read_text())['datasets'][task]['clean_sha256']
 assert sha(root/'inputs'/dataset(task)/'clean02A.csv')==expected_clean,'Frozen02A clean bytes differ'
 name=dataset(task);p=root/'inputs'/name;clean=read_csv(p/'clean02A.csv');comp=read_csv(p/'compounds.csv');features=np.load(p/'features.npz',allow_pickle=False);ids=features['compound_ids'].astype(str);assert len(ids)==len(set(ids))==len(clean)==len(comp);clean=clean.set_index('compound_id').loc[ids].reset_index();comp=comp.set_index('compound_id').loc[ids].reset_index();assert np.array_equal(clean.canonical_smiles,comp.canonical_smiles) and np.array_equal(clean.group_id,comp.group_id) and np.array_equal(clean.equivalence_key,comp.equivalence_key);assert comp.canonical_smiles.tolist()==sorted(comp.canonical_smiles.tolist());y=clean.response.to_numpy(dtype=float);eq=comp.equivalence_key.to_numpy(dtype=str);groups=np.array(['EQ_'+hashlib.sha256(s.encode()).hexdigest()[:24] for s in eq]);assert len(set(groups))==len(set(eq));scaf=comp.group_id.to_numpy(dtype=str);dev=comp.development_only.astype(str).str.lower().eq('true').to_numpy();n=len(ids)
 lineage=read_csv(p/'lineage02A.csv');assert set(lineage.compound_id)==set(ids);assert lineage.source_row_id.is_unique;lookup={s:i for i,s in enumerate(ids)};assert np.allclose(lineage.aggregated_response.to_numpy(dtype=float),np.array([y[lookup[s]] for s in lineage.compound_id]),atol=1e-12,rtol=0)
 gates=[]
 if task=='regression':
  assert n>=300 and len(set(scaf))>=50 and np.percentile(y,95)-np.percentile(y,5)>=1
  histgroups={str(comp.loc[i,'group_id']) for i in range(n) if comp.loc[i,'equivalence_key'] in heq or set(json.loads(comp.loc[i,'scaffold_keys']))&hsc or any(s.startswith('ACYCLIC:') for s in json.loads(comp.loc[i,'scaffold_keys']))};assert np.array_equal(dev,np.isin(scaf,list(histgroups))),'Historical flags differ from full1500component policy'
  forced_keys=set(eq[dev]);forced=np.isin(eq,list(forced_keys));eligible=np.flatnonzero(~forced);force=np.flatnonzero(forced);assert len(eligible)>0.2*n
  candidates=[]
  for seed in range(42,52):
   aa,bb=next(GroupShuffleSplit(n_splits=1,test_size=.2*n/len(eligible),random_state=seed).split(eligible,groups=eq[eligible]));tr=np.sort(np.r_[force,eligible[aa]]);te=np.sort(eligible[bb]);candidates.append((seed,tr,te))
 else:
  assert n>=1000 and min(np.bincount(y.astype(int)))>=150 and len(set(scaf))>=100
  forced=np.zeros(n,dtype=bool);candidates=[(f,tr,te) for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(n),y,eq))]
 for label,tr,te in candidates:
  ok=.15<=len(te)/n<=.25 and len(te)>=(60 if task=='regression' else 200) and len(set(groups[te]))>=10 and not set(groups[tr])&set(groups[te]) and not forced[te].any()
  if task=='regression':ok=ok and np.ptp(y[tr])>0 and np.ptp(y[te])>0
  else:ok=ok and min(np.bincount(y[te].astype(int),minlength=2))>=25
  cv=None;cv_n=None
  if ok:
   for k in [5,3]:
    splitter=GroupKFold(k) if task=='regression' else StratifiedGroupKFold(k,shuffle=True,random_state=42);folds=list(splitter.split(np.zeros(len(tr)),y[tr],eq[tr]));good=True
    for fi,va in folds:
     if set(groups[tr[fi]])&set(groups[tr[va]]):good=False
     if task=='classification' and (min(np.bincount(y[tr[fi]].astype(int),minlength=2))<10 or min(np.bincount(y[tr[va]].astype(int),minlength=2))<10):good=False
     if task=='regression' and (np.ptp(y[tr[fi]])==0 or np.ptp(y[tr[va]])==0):good=False
    if good:cv=folds;cv_n=k;break
   ok=cv is not None
  gates.append({'seed_or_fold':label,'n_train':len(tr),'n_test':len(te),'test_fraction':len(te)/n,'test_equivalence_groups':len(set(groups[te])),'class_counts':{str(i):int((y[te]==i).sum()) for i in [0,1]} if task=='classification' else None,'cv_folds':cv_n,'pass':bool(ok)})
  if ok:break
 else:raise RuntimeError('No random split meets frozen gates '+task)
 base=root/'train_inputs'/name;base.mkdir(parents=True,exist_ok=True);sealed=root/'sealed'/name;sealed.mkdir(parents=True,exist_ok=True)
 for folder,ix in [(base,tr),(sealed,te)]:
  np.savez_compressed(folder/'features.npz',compound_ids=ids[ix],group_ids=groups[ix],primary_scaffold_groups=scaf[ix],X=features['X'][ix],descriptors=features['descriptors'][ix],descriptor_names=features['descriptor_names']);pd.DataFrame({'compound_id':ids[ix],'group_id':groups[ix],'response':y[ix]}).to_csv(folder/'labels.csv',index=False,float_format='%.17g')
 foldrows=[]
 for f,(fi,va) in enumerate(cv):
  for role,ix in [('fit',fi),('validation',va)]:foldrows.extend({'fold':f,'role':role,'compound_id':ids[tr[i]],'group_id':groups[tr[i]]} for i in ix)
 pd.DataFrame(foldrows).to_csv(base/'cv.csv',index=False);membership=comp.copy();membership['equivalence_group_id']=groups;membership['forced_historical_equivalence_train']=forced;membership['split']=np.where(np.isin(np.arange(n),te),'test','train');membership.to_csv(root/f'{name}_membership.csv',index=False)
 original=read_csv(R/'training_inputs'/name/'split.csv');primary_test=set(original.loc[original.split=='test','compound_id']);shared=set(scaf[tr])&set(scaf[te]);summary={'n_train':len(tr),'n_test':len(te),'cv_folds':cv_n,'selected_seed_or_fold':label,'attempted_gates':gates,'equivalence_groups_train':len(set(groups[tr])),'equivalence_groups_test':len(set(groups[te])),'equivalence_overlap':0,'primary_scaffold_groups_shared':len(shared),'test_rows_with_scaffold_in_random_training':int(np.isin(scaf[te],list(shared)).sum()),'CYP_forced_rows':int(forced.sum()),'CYP_historical_component_records_checked':len(history['keys']) if task=='regression' else None,'primary_test_rows_in_random_train':len(primary_test&set(ids[tr])),'primary_test_rows_in_random_test':len(primary_test&set(ids[te])),'primary_holdout_already_exposed':True,'concentration_cap25percent':'specific to primary scaffold hERG; not imposed on equivalence-random comparison','lineage_rows_verified':len(lineage),'features_reused_not_recalculated':True};result['tasks'][task]=summary
result['splitter_group_values']='Original canonical equivalence_key strings; EQ_SHA256 prefixes are display IDs only and never used to change split-group sort order.'
atomic_json(root/'split_preflight.json',result);print(json.dumps(result))
