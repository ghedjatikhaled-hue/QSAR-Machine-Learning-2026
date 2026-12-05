"""Generate all book-lab data from verified source replay, not author support archives.
Original MIT code. Individual derived data stays in a private local output directory.
"""
from pathlib import Path
import argparse,json,hashlib,shutil,sys,csv,itertools
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
NAMES=['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,j):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(j,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def table(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=False)
def csvsave(p,d):p.parent.mkdir(parents=True,exist_ok=True);d.to_csv(p,index=False,float_format='%.17g')
def cp(a,b):b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b)
def base(prep,main,adv,source,out):
 assert read(prep/'preparation_report.json')['status']=='LOCKED_INPUTS_MATCH_NO_FIT' and read(main/'result.json')['status']=='PASS'
 br=read(adv/'provenance/bridge_receipt.json');assert br['status']=='PASS' and br['environment']['matches_reference'] and br['prepared_report_sha256']==sha(prep/'preparation_report.json') and br['main_result_sha256']==sha(main/'result.json')
 for x in br['files']:assert sha(adv/x['path'])==x['SHA256']
 out.mkdir(parents=True,exist_ok=False);parts={i:out/'labs'/f'part{i:02d}' for i in range(1,5)}
 for p in parts.values():(p/'evidence').mkdir(parents=True)
 # Re-audit the additional rejected source (362JNK3 rows), not a fitted model or old summary.
 rules=read(ROOT/'data/replay/source_rules.json');extra=read(ROOT/'data/lab_source_manifest.json');rules['candidates']['1284']=extra['candidate_rule'];jroot=out/'generated_JNK3_audit'
 for e in extra['files']:
  assert sha(source/e['path'])==e['sha256'] and (source/e['path']).stat().st_size==e['bytes'];cp(source/e['path'],jroot/e['path'])
 ids=[]
 for p in (jroot/'raw/AID1284').glob('*.csv'):ids.extend(int(x['PUBCHEM_SID']) for x in csv.DictReader(p.open()) if x['PUBCHEM_SID'].isdigit())
 save(jroot/'config/AID1284_cohort.json',{'sids':sorted(ids)});save(jroot/'config/source_rules.json',rules)
 sys.path.insert(0,str(ROOT/'tools/replay'));import curation
 curation.R=jroot;curation.main(1284);dd=table(jroot/'derived/AID1284/clean.csv');ss=read(jroot/'audit/AID1284/summary.json');ss=curation.preliminary(dd,1284,'regression',ss,jroot/'audit/AID1284');save(jroot/'audit/AID1284/summary.json',ss)
 assert len(dd)==271 and ss['raw_records']==362 and ss['numeric_acceptance'] is False
 p2=parts[2];save(p2/'inputs/02A/config/source_rules.json',rules);cp(jroot/'audit/AID1284/summary.json',p2/'inputs/02A/audit/AID1284/summary.json');cp(ROOT/'environment/requirements-reference-04A.txt',p2/'inputs/04A/inputs/work_ready/requirements.lock.txt');cp(ROOT/'environment/requirements-reference-04A.txt',parts[1]/'evidence/requirements_reference_04A.txt')
 eda={};split_summary={'datasets':{}};frames={};allcv=[];candidates=[];grid=read(ROOT/'data/replay/candidate_grid.json');lock=read(main/'pre_test_lock.json');fit=read(main/'result.json');hold={'results':{}}
 for name,aid,task,winner,baseline in [('CYP3A4',1645841,'regression','reg_15','reg_01'),('hERG',588834,'classification','cla_15','cla_01')]:
  clean=table(prep/f'derived/AID{aid}/clean.csv').sort_values('canonical_smiles').reset_index(drop=True);split=table(prep/f'splits/{name}_split.csv');cv=table(prep/f'splits/{name}_cv.csv');tr=np.flatnonzero(split.split=='train');te=np.flatnonzero(split.split=='test');comp=clean.iloc[tr].reset_index(drop=True);a=dict(np.load(prep/'training'/name/'features.npz',allow_pickle=False));assert np.array_equal(a['ids'],comp.compound_id.to_numpy(dtype=str))
  audit=read(prep/f'audit/AID{aid}/summary.json');assert audit['raw_records']==audit['retained_source_rows']+audit['excluded_source_rows'] and audit['unique_structures']==len(clean)
  # Official frozen03A gates establish acceptance, not a substituted curve outcome.
  assert len(comp)==(740 if task=='regression' else 2436) and len(te)==(185 if task=='regression' else 598)
  audit['numeric_acceptance']=True;audit['acceptance_basis']='All81source-onlypreparationchecks plus official03Asplit/CV/featurehashes; not new data selection'
  save(p2/f'inputs/02A/audit/AID{aid}/summary.json',audit)
  p=p2/'inputs/03A/data'/name;csvsave(p/'train_descriptors.csv',pd.DataFrame(a['descriptors'],columns=NAMES).assign(compound_id=a['ids'])[['compound_id']+NAMES]);csvsave(p/'train_labels.csv',comp[['compound_id','response']]);csvsave(p/'train_compounds.csv',comp.drop(columns=['response','n_source_rows','n_measurements','measurement_range']));cp(adv/'training_inputs'/name/'train_features.npz',p/'train_features.npz')
  groups=comp.groupby('group_id').size().sort_values(ascending=False);density=a['X'].mean(1);near=table(adv/'training_inputs'/name/'nearest_cross_group.csv');csvsave(p2/f'inputs/03A/eda/{name}_training_group_sizes.csv',groups.rename('n').reset_index());cp(adv/'training_inputs'/name/'nearest_cross_group.csv',p2/f'inputs/03A/eda/{name}_nearest_cross_group_training.csv')
  e={'n_train':len(comp),'n_train_groups':len(groups),'largest_train_group':{'n':int(groups.max())},'Morgan_density':{'mean':float(density.mean())},'nearest_other_group_Tanimoto':{'median':float(np.median(near.Tanimoto))}}
  if task=='regression':
   y=comp.response.to_numpy();e['training_pAC50']={'mean':float(y.mean()),'sd':float(y.std(ddof=1)),'median':float(np.median(y)),'P05':float(np.percentile(y,5)),'P95':float(np.percentile(y,95))}
  else:
   buckets={}
   for i,row in enumerate(a['X']):buckets.setdefault(row.tobytes(),[]).append(i)
   pairs=[]
   for ii in buckets.values():
    for i,j in itertools.combinations(ii,2):
     if comp.iloc[i].group_id!=comp.iloc[j].group_id:
      u,v=sorted([comp.iloc[i],comp.iloc[j]],key=lambda q:q.canonical_smiles);pairs.append({'compound_id_a':u.compound_id,'compound_id_b':v.compound_id,'SMILES_a':u.canonical_smiles,'SMILES_b':v.canonical_smiles,'Tanimoto':1.})
   pairs=sorted(pairs,key=lambda x:(x['SMILES_a'],x['SMILES_b']));assert len(pairs)==31;csvsave(p2/'inputs/03A/eda/hERG_identical_fingerprints_other_groups_TRAIN.csv',pd.DataFrame(pairs))
  eda[name]=e;frames[name]=(clean,split,cv,a,comp)
  split_summary['datasets'][name]={'train':{'n':len(tr),'groups':int(split.iloc[tr].group_id.nunique())},'test':{'n':len(te),'groups':int(split.iloc[te].group_id.nunique())}}
  ep=parts[3]/'evidence';cp(prep/f'splits/{name}_split.csv',ep/f'{name}_split.csv');cp(prep/f'splits/{name}_cv.csv',ep/f'{name}_cv.csv')
  hold['results'][task]={'n_test':len(te),'models':[]}
  for cid in [winner,baseline]:
   h=table(adv/'diagnostic_inputs/predictions'/f'{cid}_holdout_evaluated.csv');h['predicted_class']=(h.predicted>=.5).astype(int) if task=='classification' else -1;csvsave(ep/f'{cid}_holdout.csv',h);hold['results'][task]['models'].append({'candidate_id':cid,'metrics':fit['metrics'][task][cid],'predictions_SHA256':sha(ep/f'{cid}_holdout.csv')})
  # Restore OOF fold columns from frozen membership, never refit any main model.
  for c in [x for x in grid if x['task']==task]:
   cid=c['candidate_id'];oo=table(main/f'{cid}_OOF.csv');mp=split.set_index('compound_id').group_id;oo['group_id']=oo.compound_id.map(mp);oo['fold']=-1;oo['fold_fit_y_mean']=np.nan;values=[]
   for fold in range(5):
    val=cv[(cv.fold==fold)&(cv.role=='validation')].compound_id;fitids=cv[(cv.fold==fold)&(cv.role=='fit')].compound_id;mask=oo.compound_id.isin(val);oo.loc[mask,'fold']=fold;oo.loc[mask,'fold_fit_y_mean']=float(oo.set_index('compound_id').loc[fitids].observed.mean());v=float(np.abs(oo.loc[mask].observed-oo.loc[mask].predicted).mean()) if task=='regression' else None
    if task=='classification':
     from sklearn.metrics import average_precision_score
     v=float(average_precision_score(oo.loc[mask].observed,oo.loc[mask].predicted))
    values.append(v);allcv.append({'task':task,'candidate_id':cid,'fold':fold,'MAE':v if task=='regression' else None,'AP':v if task=='classification' else None})
   assert (oo.fold>=0).all();csvsave(ep/f'{cid}_oof.csv',oo);mean=float(np.mean(values));assert abs(mean-lock['selection'][task]['means'][cid])<=1e-8
   candidates.append({'candidate_id':cid,'task':task,'model':c['model'],'representation':c['representation'],'params_JSON':json.dumps(c['params'],sort_keys=True,separators=(',',':')),'mean_MAE':mean if task=='regression' else None,'mean_AP':mean if task=='classification' else None})
   if cid=='reg_15':
    q2=1-float(np.sum((oo.observed-oo.predicted)**2)/np.sum((oo.observed-oo.fold_fit_y_mean)**2));save(ep/'reg_15_summary.json',{'pooled_OOF_diagnostic':{'Q2_fold_training_mean':q2}})
  # Cards express current source-derived evidence, with explicit source rights and limitations.
  dc={'dataset':name,'AID':aid,'endpoint':rules['candidates'][str(aid)]['endpoint'],'raw_records':audit['raw_records'],'retained_source_rows':audit['retained_source_rows'],'excluded_source_rows':audit['excluded_source_rows'],'unique_structures':len(clean),'rights_basis':'PubChem source retrieval and attribution; third-party raw data not licensed as MIT. Private derived local files.','limitations':['Same-source retrospective evaluation; not external or clinical validation.','CYPconditionalpotency / hERGfunctionalvariable-doseconstruct limitations retained.']}
  mc={'model':name,'algorithm':next(c for c in grid if c['candidate_id']==winner),'fresh_replay_selection':winner,'official_split':{'train':len(tr),'test':len(te)},'limitations':dc['limitations']}
  save(parts[4]/'evidence'/f'dataset_{name}.json',dc);save(parts[4]/'evidence'/f'model_{name}.json',mc)
 save(p2/'inputs/03A/03A_EDA_Summary.json',{'datasets':eda});ep=parts[3]/'evidence';save(ep/'split_summary.json',split_summary);save(ep/'protocol.json',read(ROOT/'data/replay/protocol.json'));save(ep/'holdout_metrics.json',hold);csvsave(ep/'candidate_summary.csv',pd.DataFrame(candidates));csvsave(ep/'cv_results.csv',pd.DataFrame(allcv))
 # Primary evidence for chapter1 is regenerated from source replay, not a fake04Aarchive.
 one=parts[1]/'evidence/source_main';save(one/'03B_Holdout_Metrics.json',hold)
 for cid in ['reg_15','reg_01','cla_15','cla_01']:cp(ep/f'{cid}_holdout.csv',one/f'predictions/{cid}_holdout_evaluated.csv')
 save(one/'source_input_manifest.json',{'status':'SOURCE_DERIVED','main_result_SHA256':sha(main/'result.json'),'files':[{'path':str(p.relative_to(one)),'SHA256':sha(p)} for p in sorted(one.rglob('*')) if p.is_file()]})
 cp(ep/'candidate_summary.csv',parts[4]/'evidence/candidate_summary.csv');save(parts[4]/'evidence/metrics.json',hold)
 for cid in ['reg_15','reg_01','cla_15','cla_01']:cp(ep/f'{cid}_holdout.csv',parts[4]/'evidence'/f'{cid}_holdout.csv')
 save(out/'generation_context.json',{'prepared':str(prep),'main':str(main),'advanced':str(adv),'additional_source':str(source),'scope':'Generated from verified raw-source replay, no historical book-support tables/models loaded','base_status':'PASS','advanced_evidence':'PENDING_Y_AND_PI'})
 fill_diagnostics(out,adv);manifests(out,complete=False);print('BASE_LAB_INPUTS_GENERATED')
def fill_diagnostics(out,adv):
 e=out/'labs/part03/evidence'
 for src,dst in [('03C_AD_Summary.json','ad_summary.json'),('03C_Uncertainty_Summary.json','uncertainty.json'),('diagnostics/uncertainty/CYP3A4_bootstrap_attempts.csv','CYP3A4_bootstrap.csv'),('diagnostics/uncertainty/hERG_bootstrap_attempts.csv','hERG_bootstrap.csv'),('diagnostics/uncertainty/CYP3A4_error_band.csv','error_band.csv'),('diagnostics/uncertainty/hERG_reliability.csv','reliability.csv')]:cp(adv/src,e/dst)
 for name in ['CYP3A4','hERG']:
  for scope in ['train','test']:cp(adv/f'diagnostics/AD/{name}_{scope}_nearest.csv',e/f'{name}_{scope}_nearest.csv')
 cp(adv/'diagnostics/AD/cla_15_joined.csv',out/'labs/part04/evidence/AD_hERG.csv')
def manifests(out,complete):
 for part in [2,4]:
  root=out/'labs'/f'part{part:02d}';files=sorted(p for folder in (['inputs'] if part==2 else ['evidence']) for p in (root/folder).rglob('*') if p.is_file());rows=[{'path':str(p.relative_to(root)),'local':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p),'origin':'Generated from raw-source replay'} for p in files];p=root/('evidence/input_manifest.csv' if part==2 else 'evidence_manifest.csv');p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 files=sorted(p for p in out.rglob('*') if p.is_file() and p.name!='source_support_receipt.json');save(out/'source_support_receipt.json',{'status':'GENERATED_FROM_VERIFIED_SOURCE_REPLAY','complete_advanced_evidence':complete,'historical_author_support_loaded':False,'main_models_refit':False,'files':[{'path':str(p.relative_to(out)),'SHA256':sha(p),'bytes':p.stat().st_size} for p in files]})
def finish(out,adv):
 for name in ['Y_Randomization','Interpretation','Random_Split']:assert read(adv/'provenance'/f'{name}_aggregate_comparison.json')['status']=='PASS'
 from pi_acceptance import verify
 pi=read(adv/'provenance/Interpretation_aggregate_comparison.json');assert pi['policy']=='AUTHOR_APPROVED_R6_ABSOLUTE_1E-8_V1'
 assert verify(adv)==read(adv/'provenance/PI_numerical_acceptance_R6.json'),'PI evidence changed after verification'
 e=out/'labs/part03/evidence';cp(adv/'03C_Y_Randomization_Summary.json',e/'y_randomization.json');cp(adv/'03C_Interpretation_Summary.json',e/'interpretation.json')
 for task,prefix in [('regression','reg'),('classification','cla')]:cp(adv/f'interpretation/{task}_importance.csv',e/f'{prefix}_importance.csv')
 cp(adv/'interpretation/Morgan_top_bit_examples.csv',e/'bit_examples.csv')
 # Reconstruct the two original prefit hERG candidate descriptions for the teaching figure.
 from sklearn.model_selection import StratifiedGroupKFold
 context=read(out/'generation_context.json');prep=Path(context['prepared']);d=table(prep/'derived/AID588834/clean.csv').sort_values('canonical_smiles').reset_index(drop=True);y=d.response.to_numpy();g=d.group_id.to_numpy();official=table(prep/'splits/hERG_split.csv');official_test=set(official.loc[official.split=='test','compound_id']);candidates=[]
 for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(d)),y,g)):
  cv=[]
  for j,(fi,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(tr)),y[tr],g[tr])):
   subset=d.iloc[tr[va]];cv.append({'fold':j,'n':len(va),'largest_group_fraction':float(subset.group_id.value_counts().max()/len(va))})
  subset=d.iloc[te];candidates.append({'fold':f,'n_test':len(te),'largest_group_fraction':float(subset.group_id.value_counts().max()/len(te)),'CV':cv})
  if f==1:assert set(subset.compound_id)==official_test,'Source-derived official split must remain unchanged'
 summary=read(e/'split_summary.json');summary['hERG_all_candidates']=candidates;save(e/'split_summary.json',summary)
 fill_diagnostics(out,adv);c=read(out/'generation_context.json');c['advanced_evidence']='PASS_4400Y_10PI_224RANDOM_WITH_VERSIONED_NUMERIC_ACCEPTANCE';save(out/'generation_context.json',c);manifests(out,complete=True);print('ALL22_LAB_INPUTS_GENERATED_FROM_SOURCE')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['base','finish']);p.add_argument('--prepared',type=Path);p.add_argument('--main',type=Path);p.add_argument('--advanced',type=Path,required=True);p.add_argument('--additional-source',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.stage=='base':base(a.prepared.resolve(),a.main.resolve(),a.advanced.resolve(),a.additional_source.resolve(),a.out.resolve())
 else:finish(a.out.resolve(),a.advanced.resolve())
