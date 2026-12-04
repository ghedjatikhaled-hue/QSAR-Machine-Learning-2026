"""Read-only no-fit preflight; run against original 02A ZIP. Does not freeze official splits."""
import argparse, hashlib, io, json, pathlib, platform, zipfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, GroupShuffleSplit

def sha(x): return hashlib.sha256(x).hexdigest()
def metrics(d, i):
    p=d.iloc[i]; sizes=p.group_id.value_counts(); counts=p.response.value_counts().sort_index()
    return {'n':len(p),'groups':len(sizes),'largest_group_id':str(sizes.index[0]),'largest_group_n':int(sizes.iloc[0]),'largest_group_fraction':float(sizes.iloc[0]/len(p)), 'classes':{str(int(k)):int(v) for k,v in counts.items()}}
def disjoint(d,tr,te):
    a,b=d.iloc[tr],d.iloc[te]
    sc=lambda p:{k for v in p.scaffold_keys for k in json.loads(v)}
    return not any(set(a[c])&set(b[c]) for c in ['compound_id','canonical_smiles','equivalence_key','group_id']) and not (sc(a)&sc(b))
def cv_info(d,tr):
    y=d.response.to_numpy();g=d.group_id.to_numpy(); folds=[]
    for f,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(tr)),y[tr],g[tr])):
        fit,val=tr[a],tr[b]; m=metrics(d,val)
        m.update(fold=f,fit_classes=metrics(d,fit)['classes'],disjoint=bool(disjoint(d,fit,val)))
        folds.append(m)
    ok=all(x['disjoint'] and min(x['classes'].get('0',0),x['classes'].get('1',0),x['fit_classes'].get('0',0),x['fit_classes'].get('1',0))>=10 for x in folds)
    return bool(ok),folds

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--out',required=True);args=p.parse_args()
    z=zipfile.ZipFile(args.archive);root='QSAR_Batch_02A/'
    assert z.testzip() is None
    digest=sha(pathlib.Path(args.archive).read_bytes());assert digest=='62f387bd2ee6fded4b22f1da2544f9a1d5f31a821c75486ea3ac726c29c6664d'
    manifest=z.read(root+'SHA256SUMS.txt').decode().splitlines()
    for l in manifest:
        h,f=l.split(maxsplit=1);assert sha(z.read(root+f))==h,f
    assert len(manifest)==147
    proto=z.read(root+'02A_Protocol_Frozen.json');assert sha(proto)=='06c9f3cc33e2debd6b87482a9d844a53982aa26c2838e2c179d40298c9911fd5'
    protocol=json.loads(proto)
    def load(aid,task):
        raw=z.read(root+f'derived/AID{aid}/clean.csv');assert sha(raw)==protocol['datasets'][task]['clean_sha256'];return pd.read_csv(io.BytesIO(raw)).sort_values('canonical_smiles').reset_index(drop=True)
    d=load(588834,'classification');n=len(d);y=d.response.to_numpy();g=d.group_id.to_numpy()
    old=pd.read_csv(io.BytesIO(z.read(root+'audit/AID588834/preliminary_split.csv')));oldte=np.flatnonzero(d.compound_id.isin(old.loc[old.split=='preliminary_test','compound_id']))
    candidates=[];chosen=None
    # Amendment: fixed original seed, scan folds 0..4, retain first passing all gates (no fit).
    for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(n),y,g)):
        m=metrics(d,te);m['fold_zero_based']=f;m['train_n']=len(tr);m['fraction']=len(te)/n;m['disjoint']=bool(disjoint(d,tr,te));m['old_gates']=bool(.15<=m['fraction']<=.25 and m['n']>=200 and m['groups']>=10 and min(m['classes'].get('0',0),m['classes'].get('1',0))>=25 and m['disjoint']);m['concentration_gate']=bool(m['largest_group_fraction']<=.25)
        cv_ok,folds=cv_info(d,tr);m['cv_gate']=cv_ok;m['cv']=folds;m['pass']=bool(m['old_gates'] and m['concentration_gate'] and cv_ok);candidates.append(m)
        if m['pass'] and chosen is None:chosen=f
    c=load(1645841,'regression');oldc=pd.read_csv(io.BytesIO(z.read(root+'audit/AID1645841/preliminary_split.csv')));te=np.flatnonzero(c.compound_id.isin(oldc.loc[oldc.split=='preliminary_test','compound_id']));tr=np.setdiff1d(np.arange(len(c)),te)
    assert disjoint(c,tr,te) and not c.iloc[te].development_only.any()
    res={'status':'LOCAL_PREFLIGHT_NOT_OFFICIAL_03A','models_fitted':0,'archive_sha256':digest,'verified_internal_files':len(manifest),'protocol_sha256':sha(proto),'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'original_herg_test':metrics(d,oldte),'chosen_fold_zero_based':chosen,'all_candidates':candidates,'CYP_original_membership_check':{'train':len(tr),'test':len(te),'test_groups':int(c.iloc[te].group_id.nunique()),'development_only_in_test':int(c.iloc[te].development_only.sum()),'disjoint':True},'note':'Different versions from Work; repeat in accepted environment and freeze official memberships before fit. Report all fold sizes and dominance; no relabeling or group splitting.'}
    pathlib.Path(args.out).write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'chosen':chosen,'candidate':next((m for m in candidates if m['fold_zero_based']==chosen),None),'CYP':res['CYP_original_membership_check']},indent=2))
if __name__=='__main__':main()
