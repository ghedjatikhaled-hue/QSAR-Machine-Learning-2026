"""Bridge the verified source-only 02A–03B outputs to the original 03C code.
MIT (original code). No historical data, archives, or fitted models required.
Heavy fits require the reference environment. Local diagnostic rechecks are explicit.
All generated individual data and local model checkpoints must remain outside Git.
"""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=ROOT/'tools/advanced'
DESCRIPTORS=['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds']
TASKS=[('regression','CYP3A4',1645841,'reg_15','reg_01'),('classification','hERG',588834,'cla_15','cla_01')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def table(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=False)
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def env_check():
    pins={k:v for k,v in (s.strip().split('==') for s in (ROOT/'environment/requirements-reference-04A.txt').read_text().splitlines() if s.strip())}
    observed={k:version(k) for k in pins};return {'python':platform.python_version(),'packages':observed,'matches_reference':platform.python_version()=='3.12.16' and observed==pins}
def write_array(p,X,V,ids,g):
    p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,X=X,descriptors=V,compound_ids=ids,group_ids=g,descriptor_names=np.asarray(DESCRIPTORS),radius=np.int16(2),fpSize=np.int16(2048),includeChirality=np.bool_(True))
def nearest(X,ids,g):
    order=np.argsort(ids,kind='stable');ref=X[order].astype(np.float32);rids=ids[order];rg=g[order];rc=ref.sum(1,dtype=np.float64);rows=[]
    with threadpool_limits(limits=2):
        for start in range(0,len(X),128):
            q=X[start:start+128].astype(np.float32);inter=(q@ref.T).astype(np.float64);union=q.sum(1,dtype=np.float64)[:,None]+rc[None,:]-inter;s=np.divide(inter,union,out=np.full_like(inter,-np.inf),where=union>0);s[g[start:start+len(q),None]==rg[None,:]]=-np.inf
            ix=np.argmax(s,axis=1);v=s[np.arange(len(q)),ix];need(np.isfinite(v).all(),'no nearest other group');rows.extend(zip(ids[start:start+len(q)],g[start:start+len(q)],rids[ix],rg[ix],v))
    return pd.DataFrame(rows,columns=['compound_id','group_id','nearest_other_group_compound_id','nearest_other_group_id','Tanimoto'])
def initialize(prep,main,out,local):
    prep=prep.resolve();main=main.resolve();out=out.resolve();need(not out.exists(),'fresh output directory required');need(out!=ROOT and not out.is_relative_to(ROOT/'tools'),'unsafe output location')
    environment=env_check();need(local or environment['matches_reference'],'reference Python and all 24 pins required; --local-diagnostics is for non-fit checks only')
    # First gate: exact source preparation and main replay completed, independent expected clean/split/feature digests.
    pr=read(prep/'preparation_report.json');fit=read(main/'result.json');lock=read(main/'pre_test_lock.json');ref=read(ROOT/'data/replay/reference_digests.json');mref=read(ROOT/'data/replay/reference_metrics.json');manifest=read(ROOT/'data/source_snapshot_manifest.json')['files'];checks=[]
    def check(ok,label):need(ok,label);checks.append(label)
    check(pr['status']=='LOCKED_INPUTS_MATCH_NO_FIT' and all(c['pass'] for c in pr['checks']),'prepared report PASS');check(fit['status']=='PASS' and fit['fits']==224 and all(c['pass'] for c in fit['comparisons']),'main replay PASS');check(lock['fit_count']==224 and lock['reference_environment_matched'] and lock['prepared_report_sha256']==sha(prep/'preparation_report.json'),'main pre-test lock bound to preparation')
    for e in manifest:
        p=prep/e['path'];check(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'source '+e['path'])
    for e in pr['artifacts']:check(sha(prep/e['path'])==e['sha256'],'artifact '+e['path'])
    out.mkdir(parents=True);shutil.copytree(TEMPLATE/'src',out/'src');shutil.copytree(TEMPLATE/'config',out/'config');(out/'environment').mkdir();shutil.copy2(ROOT/'environment/requirements-reference-04A.txt',out/'environment/requirements-reference-04A.txt');save(out/'environment/runtime.json',environment)
    for name in ['provenance','logs','diagnostics','figures','diagnostic_inputs/predictions','interpretation/reference','random/inputs']:(out/name).mkdir(parents=True,exist_ok=True)
    rules=read(TEMPLATE/'config/training_rules.json');aggregate=read(TEMPLATE/'config/reference_aggregates.json');grid=read(TEMPLATE/'config/candidate_grid.json');cvref=read(TEMPLATE/'config/training_cv_reference.json');plan=read(TEMPLATE/'config/03C_Local_Preflight.json')['tasks']
    summary={'results':{}};data=[];permutation_checks=0
    # No historical per-molecule table is loaded. Each file is reconstructed from source-only preparation / predictions.
    for task,name,aid,winner,baseline in TASKS:
        rr=ref[name];base=out/'training_inputs'/name;base.mkdir(parents=True);rnd=out/'random/inputs'/name;rnd.mkdir();cleanp=prep/f'derived/AID{aid}/clean.csv';sp=prep/f'splits/{name}_split.csv';cv=prep/f'splits/{name}_cv.csv'
        check(sha(cleanp)==rr['clean_sha256'] and sha(sp)==rr['split_sha256'] and sha(cv)==rr['cv_sha256'],name+' clean/split/CV frozen SHA');d=table(cleanp).sort_values('canonical_smiles').reset_index(drop=True);ids=d.compound_id.to_numpy(dtype=str);g=d.group_id.to_numpy(dtype=str);y=d.response.to_numpy(dtype=float);check(len(d)==rr['n'] and d.compound_id.is_unique,name+' population')
        spd=table(sp).set_index('compound_id').loc[ids];check(np.array_equal(spd.group_id.to_numpy(dtype=str),g),name+' split group IDs');tr=np.flatnonzero(spd.split.to_numpy()=='train');te=np.flatnonzero(spd.split.to_numpy()=='test');check(not set(g[tr])&set(g[te]) and len(tr)+len(te)==len(d),name+' nonoverlap')
        X=np.empty((len(d),2048),np.uint8);V=np.empty((len(d),6),float)
        for mode,ix in [('training',tr),('sealed',te)]:
            with np.load(prep/mode/name/'features.npz',allow_pickle=False) as f:
                check(np.array_equal(f['ids'],ids[ix]) and np.array_equal(f['groups'],g[ix]) and np.array_equal(f['y'].astype(float),y[ix]),name+' '+mode+' alignment');X[ix]=f['X'];V[ix]=f['descriptors']
        check(digest(X.tobytes())==rr['fingerprint_sha256'] and digest(V.astype('<f8').tobytes())==rr['descriptors_sha256'],name+' arrays frozen digests');check(np.isin(X,[0,1]).all() and np.isfinite(V).all(),name+' array validity')
        write_array(base/'train_features.npz',X[tr],V[tr],ids[tr],g[tr]);write_array(out/'diagnostic_inputs'/f'{name}_test_features.npz',X[te],V[te],ids[te],g[te]);write_array(rnd/'features.npz',X,V,ids,g)
        for ix,p in [(tr,base/'train_labels.csv'),(te,out/'diagnostic_inputs'/f'{name}_test_labels.csv')]:pd.DataFrame({'compound_id':ids[ix],'group_id':g[ix],'response':y[ix]}).to_csv(p,index=False,float_format='%.17g')
        shutil.copy2(sp,base/'split.csv');shutil.copy2(cv,base/'cv.csv');shutil.copy2(cleanp,rnd/'clean02A.csv');shutil.copy2(prep/f'audit/AID{aid}/activity_to_compound.csv',rnd/'lineage02A.csv')
        cols=['compound_id','canonical_smiles','InChIKey','equivalence_key','scaffold_keys','group_id','development_only','source_CIDs','source_SIDs'];d[cols].to_csv(rnd/'compounds.csv',index=False)
        if task=='regression':d.iloc[tr][cols].to_csv(out/'interpretation/reference/CYP3A4_train_compounds.csv',index=False)
        near=nearest(X[tr],ids[tr],g[tr]);check(abs(np.percentile(near.Tanimoto,5,method='linear')-rules[task]['AD_threshold']['value'])<1e-12,name+' AD training threshold');near.to_csv(base/'nearest_cross_group.csv',index=False,float_format='%.17g')
        check(digest(('\n'.join(ids[tr])+'\n').encode())==plan[task]['train_id_order_sha256'],name+' frozen train order')
        rng=np.random.default_rng(42)
        for e in plan[task]['permutation_index_plan']:
            ix=rng.permutation(len(tr));check(digest(ix.astype('<i8').tobytes())==e['permutation_index_sha256_le_i8'],name+' Y permutation '+str(e['iteration']));permutation_checks+=1
        # Verify all 44 candidate OOF membership and primary means independently using the generated fold membership.
        cvdf=table(cv);cvmain=table(main/f'{name}_CV.csv');lookup={v:i for i,v in enumerate(ids[tr])}
        from sklearn.metrics import mean_absolute_error, average_precision_score
        from sklearn.metrics import mean_squared_error,r2_score,roc_auc_score,brier_score_loss
        score=mean_absolute_error if task=='regression' else average_precision_score
        for cand in [c for c in grid if c['task']==task]:
            cid=cand['candidate_id'];oo=table(main/f'{cid}_OOF.csv');check(oo.compound_id.is_unique and set(oo.compound_id)==set(ids[tr]),cid+' OOF IDs');oo=oo.set_index('compound_id').loc[ids[tr]].reset_index();check(np.array_equal(oo.observed.to_numpy(dtype=float),y[tr]) and np.isfinite(oo.predicted).all(),cid+' OOF observed');vals=[]
            for f in range(5):
                mem=cvdf[(cvdf.fold==f)&(cvdf.role=='validation')].compound_id;ii=np.array([lookup[v] for v in mem]);v=float(score(y[tr][ii],oo.predicted.to_numpy(dtype=float)[ii]));record=cvmain[(cvmain.candidate_id==cid)&(cvmain.fold==f)];check(len(record)==1 and abs(v-float(record.primary_metric.iloc[0]))<=1e-8,cid+' fold '+str(f));vals.append(v)
            check(abs(np.mean(vals)-lock['selection'][task]['means'][cid])<=1e-8,cid+' CV mean')
            if cid in [winner,baseline]:
                oo.to_csv(out/'diagnostic_inputs'/f'{cid}_OOF.csv',index=False,float_format='%.17g')
                if cid==winner:oo.to_csv(out/'interpretation/reference'/f'{cid}_OOF.csv',index=False,float_format='%.17g')
        check(lock['selection'][task]['selected']==winner and lock['selection'][task]['baseline']==baseline and abs(lock['selection'][task]['means'][winner]-cvref[task]['winner_mean'])<=1e-8,name+' selection and frozen mean')
        if task=='regression':
            oof=table(out/'diagnostic_inputs'/f'{winner}_OOF.csv');check(abs(np.percentile(abs(oof.observed-oof.predicted),95,method='linear')-rules[task]['descriptive_error_band']['value'])<1e-12,name+' OOF descriptive error band')
        summary['results'][task]={'models':[]}
        for cid in [winner,baseline]:
            p=table(main/f'{cid}_holdout.csv');check(p.compound_id.is_unique and set(p.compound_id)==set(ids[te]),cid+' test IDs');p=p.set_index('compound_id').loc[ids[te]].reset_index();yy=p.observed.to_numpy(dtype=float);pred=p.predicted.to_numpy(dtype=float);check(np.array_equal(yy,y[te]) and np.isfinite(pred).all(),cid+' test label/prediction alignment')
            metrics=fit['metrics'][task][cid];expected=mref[task]['metrics'][cid]
            for k,v in expected.items():check((abs(metrics[k]-v)<=1e-8 if isinstance(v,(float,int)) else metrics[k]==v),cid+' reference metric '+k)
            actual={'MAE':mean_absolute_error(yy,pred),'RMSE':np.sqrt(mean_squared_error(yy,pred)),'R2':r2_score(yy,pred)} if task=='regression' else {'AP':average_precision_score(yy,pred),'ROC_AUC':roc_auc_score(yy,pred),'Brier':brier_score_loss(yy,pred)}
            for k,v in actual.items():check(abs(v-metrics[k])<=1e-8,cid+' recomputed '+k)
            pd.DataFrame({'compound_id':ids[te],'group_id':g[te],'predicted':pred,'response':yy}).to_csv(out/'diagnostic_inputs/predictions'/f'{cid}_holdout_evaluated.csv',index=False,float_format='%.17g');summary['results'][task]['models'].append({'candidate_id':cid,'metrics':metrics})
    shutil.copy2(prep/'provenance/historical_exclusion_keys.json',out/'random/inputs/historical_exclusion_keys.json');save(out/'diagnostic_inputs/03B_Pre_Test_Lock.json',{'scope':'DERIVED_FROM_COMPLETED_SOURCE_REPLAY_NOT_ORIGINAL_LOCK','source_pre_test_sha256':sha(main/'pre_test_lock.json'),'training_derived_rules':rules});save(out/'diagnostic_inputs/03B_Holdout_Metrics.json',summary)
    # Freeze generated inputs, copied scripts and reference configuration before any further fit. Include the source-derived inputs to guard subsequent stages.
    files=[p for folder in ['src','config','environment','training_inputs','diagnostic_inputs','interpretation/reference','random/inputs'] for p in (out/folder).rglob('*') if p.is_file()]
    freeze=[{'path':str(p.relative_to(out)),'SHA256':sha(p),'bytes':p.stat().st_size} for p in sorted(files)]
    yfiles=[x for x in freeze if x['path'].split('/')[0] in ['src','config','environment','training_inputs']];save(out/'provenance/Y_input_freeze.json',{'files':yfiles})
    save(out/'provenance/bridge_receipt.json',{'status':'PASS','scope':'SOURCE_ONLY_03C_INPUT_BRIDGE','checks':len(checks),'check_labels':checks,'permutation_index_checks':permutation_checks,'environment':environment,'local_diagnostics_only':local,'prepared_report_sha256':sha(prep/'preparation_report.json'),'main_result_sha256':sha(main/'result.json'),'main_lock_sha256':sha(main/'pre_test_lock.json'),'files':freeze,'historical_03C_individual_data_copied':False,'primary_refits':0});print('BRIDGE_PASS',len(checks),'permutation plans',permutation_checks)

def compare(out,stage):
    # Compare aggregate numerical outputs and categorical values, not nondeterministic timestamps or path hashes.
    ref=read(out/'config/reference_aggregates.json');j=read(out/f'03C_{stage}_Summary.json');expected=ref[stage]
    if stage in ['AD','Y_Randomization']:actual=j['tasks']
    elif stage=='Uncertainty':actual={'tasks':j['tasks'],'descriptive_band':j['descriptive_band'],'reliability':j['reliability']}
    elif stage=='Interpretation':actual={'tasks':j['tasks']}
    else:actual={k:j[k] for k in expected}
    count=0;diff=[]
    def rec(e,a,path):
        nonlocal count
        if isinstance(e,dict):
            for k,v in e.items():
                if k in ['OOF_baseline_max_abs_differences']:continue
                rec(v,a.get(k) if isinstance(a,dict) else None,path+'/'+k)
        elif isinstance(e,list):
            if not isinstance(a,list) or len(e)!=len(a):diff.append(path+' length');return
            for i,v in enumerate(e):rec(v,a[i],path+'/'+str(i))
        else:
            count+=1;ok=(isinstance(a,(float,int)) and not isinstance(a,bool) and abs(a-e)<=1e-8) if isinstance(e,(int,float)) and not isinstance(e,bool) else e==a
            if not ok:diff.append({'path':path,'expected':e,'observed':a})
    rec(expected,actual,stage);p=out/'provenance'/f'{stage}_aggregate_comparison.json'
    strict={'status':'PASS' if not diff else 'MISMATCH','checks':count,'mismatches':diff,'atol':1e-8}
    if stage=='Interpretation':
        from pi_acceptance import verify,require
        # Always preserve exact-count comparison. Only three sign-count fields per task may be revised.
        legacy=out/'provenance/Interpretation_exact_sign_comparison.json'
        if legacy.exists():require(read(legacy)==strict,'original strict receipt differs')
        else:save(legacy,strict)
        if p.exists():raise ValueError('Existing aggregate receipt must be preserved in separate immutable run before rechecking')
        audit=verify(out)
        allowed={f'Interpretation/tasks/{task}/{name}_mean_features' for task in ['regression','classification'] for name in ['negative','zero','positive']}
        # Summary exact counts must match each saved per-feature table, both original and observed.
        for task,t in audit['tasks'].items():
            for key,label in [('negative','negative'),('zero','near_zero'),('positive','positive')]:
                field=key+'_mean_features';require(expected['tasks'][task][field]==t['exact_sign_counts_original'][label] and actual['tasks'][task][field]==t['exact_sign_counts_observed'][label],'exact count/table discrepancy '+task+'/'+field)
        residual=[x for x in diff if not isinstance(x,dict) or x['path'] not in allowed]
        save(out/'provenance/PI_numerical_acceptance_R6.json',audit)
        save(p,{'status':'PASS' if not residual else 'MISMATCH','checks':count,'mismatches':residual,'atol':1e-8,'policy':audit['policy'],'strict_exact_count_status':strict['status'],'strict_mismatches':diff,'feature_comparisons':sum(t['numeric_comparisons'] for t in audit['tasks'].values())})
        need(not residual,f'{stage} non-sign aggregate comparison failed: {len(residual)}')
    else:
        save(p,strict);need(not diff,f'{stage} aggregate comparison failed: {len(diff)}')
    print(stage,'aggregate comparisons',count)

def check_random_split(out):
    ref=read(out/'config/random_split_reference.json');checks=[]
    for name,files in ref.items():
        for rel,e in files.items():
            t=table(out/rel)[e['columns']];actual=digest(t.to_csv(index=False,lineterminator='\n').encode());checks.append({'path':rel,'rows':len(t),'expected':e['semantic_csv_sha256'],'actual':actual,'pass':len(t)==e['rows'] and actual==e['semantic_csv_sha256']})
    status='PASS' if all(x['pass'] for x in checks) else 'STOP_BEFORE_RANDOM_FIT'
    p=out/'provenance/random_split_comparison.json'
    if p.exists():need(read(p)=={'status':status,'checks':checks},'split verification receipt changed')
    else:save(p,{'status':status,'checks':checks})
    need(status=='PASS','random split or CV membership differs; do not fit: '+str([x['path'] for x in checks if not x['pass']]))
    print('RANDOM_SPLIT_MATCH',len(checks))

def stages(out,stage):
    out=out.resolve();receipt=read(out/'provenance/bridge_receipt.json');need(receipt['status']=='PASS','bridge gate');need(not sys.flags.optimize,'assertions must be enabled');local=receipt['local_diagnostics_only'];current=env_check()
    need(current==receipt['environment'],'runtime changed since bridge')
    for f in receipt['files']:need(sha(out/f['path'])==f['SHA256'],'changed frozen input '+f['path'])
    if stage not in ('diagnostics','split-check'):need(not local and current['matches_reference'],'heavy fits blocked outside matching reference environment')
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='2',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    # Never load model checkpoints from an archive or another user. Heavy commands create their own local checkpoints. Run in a trusted private workspace.
    def run(script,*args):subprocess.run([sys.executable,'-u','src/'+script+'.py',*map(str,args)],cwd=out,env=env,check=True)
    def bounded(name,script,*args):run('stage_runner',name,sys.executable,'-u','src/'+script+'.py',*args)
    if stage=='diagnostics':
        need(not (out/'03C_AD_Summary.json').exists(),'diagnostics already produced; use fresh directory for repeat')
        bounded('AD','ad_diagnostics');bounded('bootstrap','uncertainty');bounded('verify_no_fit','verify_diagnostics','--no-fit');compare(out,'AD');compare(out,'Uncertainty')
    elif stage=='y':
        need(not (out/'03C_Y_Randomization_Summary.json').exists(),'Y already completed');run('run_y');bounded('verify_y','verify_y');compare(out,'Y_Randomization')
    elif stage=='importance':
        need(not (out/'03C_Interpretation_Summary.json').exists(),'importance completed');need((out/'provenance/no_fit_verification.json').exists(),'run diagnostics first');p=out/'provenance/importance_input_freeze.json'
        if not p.exists():bounded('freeze_importance','freeze_diagnostic_inputs','importance')
        run('run_importance');bounded('importance_summary','importance_summary');bounded('verify_full_diagnostics','verify_diagnostics');compare(out,'Interpretation')
    elif stage=='split-check':
        if not (out/'random/split_preflight.json').exists():bounded('random_prepare','random_prepare')
        check_random_split(out)
    elif stage=='random':
        need(not (out/'random/locks/selection.json').exists(),'existing random selection; preserve state, do not overwrite')
        if not (out/'random/split_preflight.json').exists():bounded('random_prepare','random_prepare')
        check_random_split(out)
        if not (out/'provenance/random_input_freeze.json').exists():bounded('freeze_random','freeze_diagnostic_inputs','random')
        run('run_random');bounded('verify_random','verify_random');compare(out,'Random_Split')
    elif stage=='figures':
        for n in ['AD','Uncertainty','Y_Randomization','Interpretation','Random_Split']:need(read(out/'provenance'/f'{n}_aggregate_comparison.json')['status']=='PASS',n+' not verified')
        bounded('figures','plot_results_03C')
    print('STAGE_FINISHED',stage)

def main():
    need(not sys.flags.optimize,'assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True);a=sp.add_parser('prepare');a.add_argument('--prepared',type=Path,required=True);a.add_argument('--main',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--local-diagnostics',action='store_true');a=sp.add_parser('run');a.add_argument('--out',type=Path,required=True);a.add_argument('--stage',choices=['diagnostics','split-check','y','importance','random','figures'],required=True);args=p.parse_args()
    if args.cmd=='prepare':initialize(args.prepared,args.main,args.out,args.local_diagnostics)
    else:stages(args.out,args.stage)
if __name__=='__main__':main()
