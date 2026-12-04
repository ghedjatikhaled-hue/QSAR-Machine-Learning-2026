"""Source-specific data audit and preliminary split feasibility. NO model fitting."""
import collections,csv,datetime,hashlib,json,math,pathlib,re,sys
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,StratifiedGroupKFold
from core import connected_groups,structure
R=pathlib.Path(__file__).resolve().parents[1]
def write_json(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def numeric(row,key):
 try:v=float(row[key])
 except (ValueError,TypeError,KeyError):raise ValueError('missing_or_invalid_'+key)
 if not math.isfinite(v):raise ValueError('nonfinite_'+key)
 return v
def stage_qc(row,key):
 if re.search(r'fail|error|invalid',row.get(key,''),re.I):raise ValueError('explicit_QC_failure')
def endpoint_values(row,aid):
 if row.get('PUBCHEM_ASSAYDATA_COMMENT'):raise ValueError('assaydata_comment')
 if aid==1284:
  if row.get('Qualifier')!='=':raise ValueError('nonexact_qualifier')
  v=numeric(row,'IC50')
  if v<=0:raise ValueError('nonpositive_IC50')
  if not .0047<=v<=93.1:raise ValueError('outside_tested_concentration')
  if numeric(row,'Rsquare')<.9:raise ValueError('curve_Rsquare_below_0_9')
  if numeric(row,'Number of DataPoints')<10:raise ValueError('insufficient_curve_points')
  y=6-math.log10(v)
  if abs(y+numeric(row,'LogIC50'))>.02:raise ValueError('log_unit_mismatch')
  return [y],[]
 if aid==588834:
  if row.get('Analysis Comment'):raise ValueError('analysis_comment')
  stage_qc(row,'Compound QC');pair=(row.get('PUBCHEM_ACTIVITY_OUTCOME'),row.get('Phenotype'))
  if pair==('Active','Inhibitor'):label=1
  elif pair==('Inactive','Inactive'):label=0
  else:raise ValueError('ambiguous_or_noninhibitory_outcome_phenotype')
  if row.get('Fit_CurveClass'):
   c=numeric(row,'Fit_CurveClass')
   if (label==1 and c>=0) or (label==0 and c!=4):raise ValueError('outcome_curve_contradiction')
  return [label],[]
 values=[];reps=[]
 for rep in range(1,6) if aid==1645841 else [0]:
  suff=f'-Replicate_{rep}' if rep else ''
  if not any(row.get(k+suff) for k in ['Phenotype','Potency','Fit_CurveClass']):continue
  rr={'replicate':rep or 'reported_single','decision':'PASS'}
  try:
   if row.get('Phenotype'+suff)!='Inhibitor':raise ValueError('not_inhibitor')
   if row.get('Analysis Comment'+suff):raise ValueError('analysis_comment')
   stage_qc(row,'Compound QC'+suff)
   if numeric(row,'Fit_CurveClass'+suff) not in [-1.1,-1.2]:raise ValueError('not_complete_inhibitory_curve')
   if abs(numeric(row,'Efficacy'+suff))<65:raise ValueError('efficacy_below_65')
   if numeric(row,'Fit_R2'+suff)<.9:raise ValueError('curve_R2_below_0_9')
   v=numeric(row,'Potency'+suff)
   if v<=0:raise ValueError('nonpositive_AC50')
   doses=[float(re.fullmatch(r'Activity at (.+) uM'+re.escape(suff),k).group(1)) for k,val in row.items() if val!='' and re.fullmatch(r'Activity at (.+) uM'+re.escape(suff),k)]
   if not doses or not min(doses)<=v<=max(doses):raise ValueError('outside_observed_doses')
   y=6-math.log10(v)
   if abs(y+numeric(row,'Fit_LogAC50'+suff))>.02:raise ValueError('log_unit_mismatch')
   values.append(y);rr['pAC50']=y
  except ValueError as e:rr.update(decision='EXCLUDE',reason=str(e))
  reps.append(rr)
 if not reps:raise ValueError('no_populated_replicates')
 if any(r['decision']=='EXCLUDE' for r in reps):
  e=ValueError('replicate_QC/'+next(r['reason'] for r in reps if r['decision']=='EXCLUDE'));e.replicates=reps;raise e
 if max(values)-min(values)>1:
  e=ValueError('conflicting_within_record_replicates');e.replicates=reps;raise e
 return values,reps
def keys(m):
 norm=rdMolStandardize.Cleanup(Chem.Mol(m));norm=rdMolStandardize.Uncharger().uncharge(norm);norm=rdMolStandardize.TautomerEnumerator().Canonicalize(norm);Chem.RemoveStereochemistry(norm)
 eq=Chem.MolToSmiles(norm,canonical=True,isomericSmiles=False);sc=[]
 for mol in [m,norm]:
  s=MurckoScaffold.GetScaffoldForMol(mol)
  sc.append(Chem.MolToSmiles(s,canonical=True,isomericSmiles=False) if s.GetNumAtoms() else 'ACYCLIC:'+eq)
 return eq,sorted(set(sc))
def history_keys():
 # All first 1500 SIDs of the 02A CYP3A4 source frame, verified against the pilot.
 raw=[]
 for p in sorted((R/'raw/AID1645841').glob('batch*.csv')):
  with p.open(newline='') as f:
   raw.extend(x for x in csv.DictReader(f) if x['PUBCHEM_SID'].isdigit())
 raw=sorted(raw,key=lambda x:int(x['PUBCHEM_SID']))[:1500]
 assert len(raw)==1500 and len({x['PUBCHEM_SID'] for x in raw})==1500
 out=[]
 for row in raw:
  m=Chem.MolFromSmiles(row.get('PUBCHEM_EXT_DATASOURCE_SMILES',''))
  if m is None:continue
  for part in Chem.GetMolFrags(m,asMols=True,sanitizeFrags=True):
   if part.GetNumHeavyAtoms():out.append({'sid':int(row['PUBCHEM_SID']),'keys':keys(part)})
 write_json(R/'provenance/historical_exclusion_keys.json',{'historical_rows':len(raw),'keys':out})
 return [x['keys'] for x in out]
def preliminary(d,aid,task,summary,ap):
 n=len(d);y=d.response.to_numpy();g=d.group_id.to_numpy();tests=[];chosen=None
 def gate(name,ok,value):tests.append({'gate':name,'pass':bool(ok),'observed':value})
 gate('unique_structures',n>=(1000 if task=='classification' else 300),n)
 gate('scaffold_groups',d.group_id.nunique()>=(100 if task=='classification' else 50),int(d.group_id.nunique()))
 if task=='regression':
  spread=float(np.percentile(y,95)-np.percentile(y,5)) if n else None;gate('P95_minus_P5_ge1',spread is not None and spread>=1,spread)
 else:
  counts=collections.Counter(map(int,y));gate('minority_ge150',len(counts)==2 and min(counts.values())>=150,dict(counts))
 if not all(t['pass'] for t in tests):
  tests.append({'gate':'preliminary_holdout_feasible','pass':None,'status':'NOT_RUN','observed':'Not attempted because a preceding numerical size/spread/class gate failed.'})
  summary['numeric_and_split_gates']=tests;summary['numeric_acceptance']=False
  return summary
 if all(t['pass'] for t in tests):
  if task=='regression':
   eligible=np.flatnonzero(~d.development_only.to_numpy())
   if len(eligible)>0 and .2*n/len(eligible)<1:
    for seed in range(42,52):
     _,ix=next(GroupShuffleSplit(n_splits=1,test_size=.2*n/len(eligible),random_state=seed).split(eligible,y[eligible],g[eligible]));te=eligible[ix];tr=np.setdiff1d(np.arange(n),te)
     if .15<=len(te)/n<=.25 and len(te)>=60 and len(set(g[te]))>=10 and np.ptp(y[tr])>0 and np.ptp(y[te])>0:
      chosen=(tr,te,seed,None);break
  else:
   for fold,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(n),y,g)):
    cc=collections.Counter(map(int,y[te]))
    if .15<=len(te)/n<=.25 and len(te)>=200 and len(cc)==2 and min(cc.values())>=25 and len(set(g[te]))>=10:
     chosen=(tr,te,42,fold);break
 gate('preliminary_holdout_feasible',chosen is not None,{'ratio_target':.2,'permitted_fraction':[.15,.25]})
 if chosen is not None:
  tr,te,seed,fold=chosen;summary['preliminary_split']={'status':'FEASIBILITY_ONLY_NOT_FINAL_03A','seed':seed,'fold':fold,'train':len(tr),'test':len(te),'test_groups':len(set(g[te])),'test_fraction':len(te)/n,'test_class_counts':dict(collections.Counter(map(int,y[te]))) if task=='classification' else None}
  gate('holdout_groups_disjoint',not set(g[tr])&set(g[te]),True)
  gate('historical_not_in_confirmatory_test',not d.iloc[te].development_only.any(),int(d.iloc[te].development_only.sum()))
  for col in ['canonical_smiles','equivalence_key']:
   gate(col+'_disjoint',not set(d.iloc[tr][col])&set(d.iloc[te][col]),True)
  sc=lambda ii:{k for v in d.iloc[ii].scaffold_keys for k in json.loads(v)}
  gate('scaffold_keys_disjoint',not sc(tr)&sc(te),True)
  cv=None
  for k in [5,3]:
   splitter=StratifiedGroupKFold(k,shuffle=True,random_state=42) if task=='classification' else GroupKFold(k)
   folds=list(splitter.split(np.zeros(len(tr)),y[tr],g[tr]));valid=True
   for itr,iva in folds:
    valid &= not bool(set(g[tr[itr]])&set(g[tr[iva]]))
    if task=='classification':
     for ii in [itr,iva]:
      co=collections.Counter(map(int,y[tr[ii]]));valid &= len(co)==2 and min(co.values())>=10
    else:valid &= bool(np.ptp(y[tr[itr]])>0 and np.ptp(y[tr[iva]])>0)
   if valid:cv=folds;summary['CV_feasible_folds']=k;break
  gate('training_group_CV_feasible',cv is not None,summary.get('CV_feasible_folds'))
  membership=d[['compound_id','group_id','development_only']].copy();membership['split']='train';membership.loc[te,'split']='preliminary_test';membership.to_csv(ap/'preliminary_split.csv',index=False)
  if cv is not None:
   records=[]
   for k,(itr,iva) in enumerate(cv,1):
    for scope,ii in [('fit_eligibility',tr[itr]),('validation_eligibility',tr[iva])]:
     for i in ii:records.append({'fold':k,'role':scope,'compound_id':d.iloc[i].compound_id,'group_id':g[i]})
   pd.DataFrame(records).to_csv(ap/'preliminary_CV_membership.csv',index=False)
 summary['numeric_and_split_gates']=tests;summary['numeric_acceptance']=all(t['pass'] for t in tests)
 return summary
def main(aid):
 cfg=json.loads((R/'config/source_rules.json').read_text());policy=cfg['candidates'][str(aid)];task=policy['task'];ap=R/f'audit/AID{aid}';dp=R/f'derived/AID{aid}';ap.mkdir(parents=True,exist_ok=True);dp.mkdir(parents=True,exist_ok=True)
 raw=[];metadata_rows=0
 for p in sorted((R/f'raw/AID{aid}').glob('batch*.csv')):
  h=hashlib.sha256(p.read_bytes()).hexdigest()
  with p.open(newline='') as f:
   reader=csv.DictReader(f)
   for row in reader:
    if not row.get('PUBCHEM_SID','').isdigit():metadata_rows+=1;continue
    raw.append((row,{'source_row_id':h+':line:'+str(reader.line_num),'raw_file':str(p.relative_to(R)),'aid':aid,'sid':row['PUBCHEM_SID'],'cid':row['PUBCHEM_CID'],'result_tag':row['PUBCHEM_RESULT_TAG'],'original_smiles':row.get('PUBCHEM_EXT_DATASOURCE_SMILES','')}))
 cohort=json.loads((R/f'config/AID{aid}_cohort.json').read_text());assert sorted(int(r['PUBCHEM_SID']) for r,b in raw)==cohort['sids'];assert len(raw)<=20000
 good=[];excluded=[];reps=[];decisions={}
 for row,b in raw:
  try:
   values,rp=endpoint_values(row,aid)
   for rr in rp:reps.append({**b,**rr})
   m,s=structure(b['original_smiles']);good.append({**b,'canonical_smiles':s,'values':values})
  except ValueError as e:
   for rr in getattr(e,'replicates',[]):reps.append({**b,**rr})
   excluded.append({**b,'reason':str(e)});decisions[b['source_row_id']]={'decision':'EXCLUDE','reason':str(e)}
 grouped=collections.defaultdict(list)
 for row in good:grouped[row['canonical_smiles']].append(row)
 clean=[];lineage=[]
 for smi,rows in sorted(grouped.items()):
  vals=[v for row in rows for v in row['values']]
  conflict=(len(set(vals))>1) if task=='classification' else (max(vals)-min(vals)>1)
  if conflict:
   for row in rows:excluded.append({**row,'reason':'conflicting_structure_measurements'});decisions[row['source_row_id']]={'decision':'EXCLUDE','reason':'conflicting_structure_measurements'}
   continue
  cid='CMP_'+hashlib.sha256(smi.encode()).hexdigest()[:20];eq,sc=keys(Chem.MolFromSmiles(smi));response=int(vals[0]) if task=='classification' else float(np.median(vals))
  clean.append({'compound_id':cid,'canonical_smiles':smi,'InChIKey':Chem.MolToInchiKey(Chem.MolFromSmiles(smi)),'equivalence_key':eq,'scaffold_keys':json.dumps(sc),'response':response,'n_source_rows':len(rows),'n_measurements':len(vals),'measurement_range':max(vals)-min(vals),'source_CIDs':';'.join(sorted(set(row['cid'] for row in rows if row['cid']))),'source_SIDs':';'.join(sorted(set(row['sid'] for row in rows)))})
  for row in rows:
   lineage.append({**{k:v for k,v in row.items() if k!='values'},'source_values':json.dumps(row['values']),'compound_id':cid,'aggregated_response':response});decisions[row['source_row_id']]={'decision':'RETAIN','compound_id':cid}
 d=pd.DataFrame(clean);history=history_keys() if aid==1645841 else []
 if len(d):
  current=[(x['equivalence_key'],json.loads(x['scaffold_keys'])) for x in clean];groups=connected_groups(current+history);d['group_id']=groups[:len(d)];oldgroups=set(groups[len(d):]);d['development_only']=[g in oldgroups or (aid==1645841 and any(k.startswith('ACYCLIC:') for k in json.loads(sc))) for g,sc in zip(d.group_id,d.scaffold_keys)]
 d.to_csv(dp/'clean.csv',index=False)
 pd.DataFrame(excluded).to_csv(ap/'exclusions.csv',index=False);pd.DataFrame(lineage).to_csv(ap/'activity_to_compound.csv',index=False);pd.DataFrame([{**b,**decisions[b['source_row_id']]} for row,b in raw]).to_csv(ap/'row_decisions.csv',index=False)
 if reps:pd.DataFrame(reps).to_csv(ap/'replicate_decisions.csv',index=False)
 summary={'aid':aid,'task':task,'endpoint':policy['endpoint'],'status':'AUDITED_NO_TRAINING','audit_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_rules_sha256':hashlib.sha256((R/'config/source_rules.json').read_bytes()).hexdigest(),'raw_records':len(raw),'metadata_csv_rows_ignored':metadata_rows,'retained_source_rows':len(lineage),'excluded_source_rows':len(excluded),'unique_structures':len(d),'retained_measurements':int(d.n_measurements.sum()) if len(d) else 0,'connected_scaffold_groups':int(d.group_id.nunique()) if len(d) else 0,'development_only_structures':int(d.development_only.sum()) if len(d) else 0,'exclusion_reasons':dict(collections.Counter(x['reason'] for x in excluded)),'mass_balance':len(lineage)+len(excluded)==len(raw),'models_fitted':0}
 assert summary['mass_balance'] and len(decisions)==len(raw)
 if len(d):summary['numeric_acceptance']=None # split gates executed separately by replay runner
 else:summary['numeric_acceptance']=False
 if aid==1284:summary['additional_unresolved_source_gates']=['Metadata warns of multiple possible campaigns; campaign-specific identifiers not provided.','Scripps depositor-specific redistribution grant not independently established.']
 write_json(ap/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)

