"""Source-only reconstruction of the frozen 02A/03A scientific inputs.
No historical archive or model file required. Never fit if a lock differs.
"""
import argparse,hashlib,json,sys,shutil,platform,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn,rdkit
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,StratifiedGroupKFold
from rdkit import Chem
from fetch_snapshot import MANIFEST,validate,digest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent/'replay'))
import curation
from split_checks import disjoint,cv_info
from core import features

def json_save(path,x):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=a.resume)
    report={'scope':'SOURCE_ONLY_PREPARATION_NO_FIT','versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'rdkit':rdkit.__version__},'checks':[],'status':'PARTIAL','datasets':{}}
    # Cache bound to exact code, inputs and environment. No reference data is cached or shipped.
    signature=digest(json.dumps({'versions':report['versions'],'code':{p.name:sha(p) for p in [Path(__file__),*(Path(__file__).parent/'replay').glob('*.py'),MANIFEST,* (ROOT/'data/replay').glob('*.json')]}},sort_keys=True).encode())
    marker=out/'replay_signature.txt'
    if a.resume:
        if not marker.is_file() or marker.read_text()!=signature:raise ValueError('Resume signature mismatch; choose a fresh output directory')
    else:marker.write_text(signature)
    cache=sqlite3.connect(out/'structure_keys.sqlite');cache.execute('CREATE TABLE IF NOT EXISTS keys(smiles TEXT PRIMARY KEY, value TEXT NOT NULL)');cache.commit()
    original_keys=curation.keys
    def cached_keys(m):
        # Input order is significant in some standardization implementations; use noncanonical SMILES.
        key=digest(m.ToBinary())
        hit=cache.execute('SELECT value FROM keys WHERE smiles=?',(key,)).fetchone()
        if hit:return tuple(json.loads(hit[0]))
        value=original_keys(m);cache.execute('INSERT OR REPLACE INTO keys VALUES(?,?)',(key,json.dumps(value)));cache.commit();return value
    curation.keys=cached_keys
    def check(n,ok,observed=None):
        report['checks'].append({'test':n,'pass':bool(ok),'observed':observed});json_save(out/'preparation_report.json',report)
        if not ok: raise ValueError('Locked input mismatch: '+n)
    try:
        entries=json.loads(MANIFEST.read_text())['files'];cohorts={1645841:[],588834:[]}
        for e in entries:
            _,sid=validate(e);aid=int(e['path'].split('/')[1][3:]);cohorts[aid].extend(map(int,sid))
            b=(a.source/e['path']).read_bytes();check('source/'+e['path'],len(b)==e['bytes'] and digest(b)==e['sha256']);q=out/e['path'];q.parent.mkdir(parents=True,exist_ok=True)
            if q.exists():check('resume_source/'+e['path'],q.read_bytes()==b)
            else:q.write_bytes(b)
        for aid,sids in cohorts.items():
            check('unique_cohort/'+str(aid),len(sids)==len(set(sids)),len(sids));json_save(out/'config'/f'AID{aid}_cohort.json',{'sids':sorted(sids)})
        shutil.copy2(ROOT/'data/replay/source_rules.json',out/'config/source_rules.json');curation.R=out
        expected=json.loads((ROOT/'data/replay/reference_digests.json').read_text())
        # Derive each dataset anew, then verify exact source-era outputs before training.
        for name,aid,task in [('CYP3A4',1645841,'regression'),('hERG',588834,'classification')]:
            curation.main(aid)
            path=out/f'derived/AID{aid}/clean.csv';ref=expected[name];actual=sha(path)
            d=pd.read_csv(path,float_precision='round_trip',keep_default_na=False).sort_values('canonical_smiles').reset_index(drop=True)
            report['datasets'][name]={'n':len(d),'clean_expected':ref['clean_sha256'],'clean_actual':actual}
            # Strict exactness: no fit on alternative data; all deviations stop before opening evaluation.
            check(name+'/clean_count',len(d)==ref['n'],len(d));check(name+'/clean_bytes',actual==ref['clean_sha256'],actual)
            y=d.response.to_numpy();g=d.group_id.to_numpy();n=len(d)
            if task=='regression':
                eligible=np.flatnonzero(~d.development_only.to_numpy());chosen=None
                for seed in range(42,52):
                    _,ix=next(GroupShuffleSplit(n_splits=1,test_size=.2*n/len(eligible),random_state=seed).split(eligible,y[eligible],g[eligible]));te=eligible[ix];tr=np.setdiff1d(np.arange(n),te)
                    if .15<=len(te)/n<=.25 and len(te)>=60 and len(set(g[te]))>=10 and np.ptp(y[tr])>0 and np.ptp(y[te])>0:chosen=(tr,te);break
                if chosen is None:raise ValueError('No frozen CYP3A4 split passed')
                tr,te=chosen;cv=list(GroupKFold(5).split(np.zeros(len(tr)),y[tr],g[tr]))
                check(name+'/no_historical_in_test',not d.iloc[te].development_only.any())
            else:
                chosen=None
                for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(n),y,g)):
                    t=d.iloc[te];counts=t.response.value_counts().reindex([0,1],fill_value=0);okcv,_=cv_info(d,tr)
                    if .15<=len(te)/n<=.25 and len(te)>=200 and t.group_id.nunique()>=10 and counts.min()>=25 and disjoint(d,tr,te) and t.group_id.value_counts().max()/len(te)<=.25 and okcv:chosen=(tr,te,f);break
                if chosen is None:raise ValueError('No frozen hERG split passed')
                tr,te,f=chosen;cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(tr)),y[tr],g[tr]))
            check(name+'/holdout_disjoint',disjoint(d,tr,te));membership=d[['compound_id','group_id','development_only']].copy();membership['split']='train';membership.loc[te,'split']='test'
            split_path=out/'splits'/f'{name}_split.csv';split_path.parent.mkdir(exist_ok=True);membership.to_csv(split_path,index=False);check(name+'/split_digest',sha(split_path)==ref['split_sha256'],sha(split_path))
            records=[]
            for fold,(fit,val) in enumerate(cv):
                aa,bb=tr[fit],tr[val];check(name+f'/fold{fold}',disjoint(d,aa,bb) and not set(np.r_[aa,bb])&set(te))
                for role,ids in [('fit',aa),('validation',bb)]:records.extend({'fold':fold,'role':role,'compound_id':d.iloc[k].compound_id,'group_id':g[k]} for k in ids)
            cvpath=out/'splits'/f'{name}_cv.csv';pd.DataFrame(records).to_csv(cvpath,index=False);check(name+'/cv_digest',sha(cvpath)==ref['cv_sha256'],sha(cvpath))
            X,V=features([Chem.MolFromSmiles(s) for s in d.canonical_smiles]);check(name+'/fingerprints',digest(X.tobytes())==ref['fingerprint_sha256']);check(name+'/descriptors',digest(V.astype('<f8').tobytes())==ref['descriptors_sha256'])
            # Export physically separated fit and test arrays; downstream reads training only until selection/refit lock.
            for scope,ii in [('train',tr),('test',te)]:
                q=out/('training' if scope=='train' else 'sealed')/name;q.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(q/'features.npz',X=X[ii],descriptors=V[ii],ids=d.iloc[ii].compound_id.to_numpy(dtype=str),groups=g[ii].astype(str),y=y[ii]);
            report['datasets'][name].update(train=len(tr),test=len(te),folds=5)
        report['status']='LOCKED_INPUTS_MATCH_NO_FIT';report['artifacts']=[{'path':str(q.relative_to(out)),'sha256':sha(q)} for q in sorted([*out.glob('training/*/*.npz'),*out.glob('sealed/*/*.npz'),*out.glob('splits/*.csv')])]
    except Exception as exc:
        report['error']=str(exc);report['status']='STOP_BEFORE_FIT';report['cached_structure_keys']=cache.execute('SELECT COUNT(*) FROM keys').fetchone()[0];json_save(out/'preparation_report.json',report);print(report['error'],file=sys.stderr);return 1
    report['cached_structure_keys']=cache.execute('SELECT COUNT(*) FROM keys').fetchone()[0];cache.close();json_save(out/'preparation_report.json',report);print(report['status']);return 0
if __name__=='__main__':raise SystemExit(main())
