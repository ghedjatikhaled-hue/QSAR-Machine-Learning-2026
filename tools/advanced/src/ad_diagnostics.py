"""Exact128-row blocked Tanimoto, frozen thresholds and saved-prediction diagnostics."""
import json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from cutils import *
out=R/'diagnostics/AD';out.mkdir(parents=True,exist_ok=True);result={'status':'COMPLETED','test_predictions_reused':True,'primary_model_fit_calls':0,'primary_model_predict_calls':0,'block_rows':128,'arithmetic':'float32 exact integer dot <=2048; float64 union/division; no uint8 overflow','tie_rule':'lexicographic canonical compound_id','within_operator':'>=','tasks':{}}
def nearest(q,r,qgroups,rgroups,rids,exclude_groups):
 order=np.argsort(rids,kind='stable');r=r[order].astype(np.float32);rgroups=rgroups[order];rids=rids[order];rc=r.sum(1,dtype=np.float64);values=[];ids=[];groups=[];zero_union_pairs=0
 for start in range(0,len(q),128):
  b=q[start:start+128].astype(np.float32);intersection=(b@r.T).astype(np.float64);union=b.sum(1,dtype=np.float64)[:,None]+rc[None,:]-intersection;zero_union_pairs+=int((union==0).sum());s=np.divide(intersection,union,out=np.full_like(intersection,-np.inf),where=union>0)
  if exclude_groups:s[qgroups[start:start+len(b),None]==rgroups[None,:]]=-np.inf
  j=np.argmax(s,axis=1);val=s[np.arange(len(b)),j];assert np.isfinite(val).all(),'no defined reference similarity';values.extend(val.tolist());ids.extend(rids[j].tolist());groups.extend(rgroups[j].tolist())
 return np.array(values),np.array(ids),np.array(groups),zero_union_pairs
with threadpool_limits(limits=2):
 for task in ['regression','classification']:
  data=load_training(task);name=data['name'];test=np.load(R/'diagnostic_inputs'/f'{name}_test_features.npz',allow_pickle=False);ti=test['compound_ids'].astype(str);tg=test['group_ids'].astype(str);assert not set(ti)&set(data['ids']) and not set(tg)&set(data['groups'])
  vals,ids,groups,zero=nearest(data['X'],data['X'],data['groups'],data['groups'],data['ids'],True)
  old=read_csv(R/'training_inputs'/name/'nearest_cross_group.csv').set_index('compound_id').loc[data['ids']];assert np.array_equal(old.group_id.to_numpy(),data['groups']);assert np.allclose(old.Tanimoto.to_numpy(dtype=float),vals,rtol=0,atol=1e-12)
  lookup={s:i for i,s in enumerate(data['ids'])};jj=np.array([lookup[s] for s in old.nearest_other_group_compound_id]);a=data['X'].astype(np.uint32);intersection=(a*a[jj]).sum(1);union=a.sum(1)+a[jj].sum(1)-intersection;assert (union>0).all();assert np.allclose(intersection/union,vals,atol=1e-12,rtol=0);assert (data['groups']!=data['groups'][jj]).all()
  pd.DataFrame({'compound_id':data['ids'],'group_id':data['groups'],'nearest_compound_id':ids,'nearest_group_id':groups,'Tanimoto':vals,'original_table_Tanimoto':old.Tanimoto.to_numpy()}).to_csv(out/f'{name}_train_nearest.csv',index=False,float_format='%.17g')
  threshold=json.loads((R/'diagnostic_inputs/03B_Pre_Test_Lock.json').read_text())['training_derived_rules'][task]['AD_threshold']['value'];assert abs(np.percentile(vals,5,method='linear')-threshold)<1e-12
  tv,nids,ngroups,tzero=nearest(test['X'],data['X'],tg,data['groups'],data['ids'],False);frame=pd.DataFrame({'compound_id':ti,'group_id':tg,'max_Tanimoto':tv,'nearest_train_compound_id':nids,'nearest_train_group_id':ngroups,'within_AD':tv>=threshold})
  frame.to_csv(out/f'{name}_test_nearest.csv',index=False,float_format='%.17g')
  compounds=read_csv(R/'random/inputs'/name/'compounds.csv').set_index('compound_id');assert set(compounds.index)==set(data['ids'])|set(ti)
  aliases=frame[frame.max_Tanimoto==1].copy();aliases['query_equivalence_key']=[compounds.loc[s,'equivalence_key'] for s in aliases.compound_id];aliases['nearest_equivalence_key']=[compounds.loc[s,'equivalence_key'] for s in aliases.nearest_train_compound_id];aliases['different_equivalence_keys']=aliases.query_equivalence_key!=aliases.nearest_equivalence_key;assert aliases.different_equivalence_keys.all();aliases.to_csv(out/f'{name}_test_aliases.csv',index=False)
  for ii in np.flatnonzero(vals==1):assert compounds.loc[data['ids'][ii],'equivalence_key']!=compounds.loc[ids[ii],'equivalence_key']
  summary={'threshold':threshold,'training_table_all_rows_verified':len(vals),'training_cross_group_alias_count':int((vals==1).sum()),'test_nearest_alias_count':int((tv==1).sum()),'zero_union_pairs_training':zero,'zero_union_pairs_test':tzero,'n_test':len(ti),'n_within':int((tv>=threshold).sum()),'coverage':float((tv>=threshold).mean()),'models':{},'AD_space':'Morgan2048; similarity is not a guarantee of performance and hERG model uses6descriptors'}
  for cid in (['reg_15','reg_01'] if task=='regression' else ['cla_15','cla_01']):
   p=read_csv(R/'diagnostic_inputs/predictions'/f'{cid}_holdout_evaluated.csv');assert p.compound_id.is_unique and set(p.compound_id)==set(ti);p=p.set_index('compound_id').loc[ti];assert np.array_equal(p.group_id.to_numpy(),tg);joined=frame.copy();joined['response']=p.response.to_numpy(dtype=float);joined['predicted']=p.predicted.to_numpy(dtype=float);joined.to_csv(out/f'{cid}_joined.csv',index=False,float_format='%.17g');subsets={}
   for label,mask in [('full',np.ones(len(ti),dtype=bool)),('within',tv>=threshold),('outside',tv<threshold)]:
    yy=joined.response.to_numpy()[mask];pp=joined.predicted.to_numpy()[mask];m=metrics(yy,pp,task)
    if task=='classification' and len(yy)==0:m.update(prevalence=None,TN=0,FP=0,FN=0,TP=0,confusion_matrix=[[0,0],[0,0]]);m['undefined_reasons']['prevalence']='empty subset'
    subsets[label]={'n':int(mask.sum()),'groups':len(set(tg[mask])),'class_counts':{str(k):int((yy==k).sum()) for k in [0,1]} if task=='classification' else None,'metrics':m}
   summary['models'][cid]=subsets
  summary['all_train_and_test_aliases_have_different_equivalence_keys_verified']=True
  result['tasks'][task]=summary
atomic_json(R/'03C_AD_Summary.json',result);print(json.dumps({t:{k:v for k,v in x.items() if k!='models'} for t,x in result['tasks'].items()}))
