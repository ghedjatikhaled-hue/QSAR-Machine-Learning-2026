"""Independent real-source teaching exercise; not a reproduction or external validation.
Requires only the first two locked CSV batches per assay obtained from PubChem.
Uses the original endpoint QC, canonical structures, duplicate conflict policy and
connected scaffold/equivalence grouping. Fixed candidates; no tuning. MIT code.
"""
import argparse,csv,json,hashlib,sys,platform
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor,DummyClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from fetch_snapshot import MANIFEST,digest,validate
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent/'replay'))
from curation import endpoint_values,keys
from core import structure,connected_groups,features
from estimators import primary_metrics,scores

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    report={'scope':'NEW_MEASURED_SOURCE_TEACHING_SUBSET_NOT_HISTORICAL_REPRODUCTION_OR_EXTERNAL_VALIDATION','versions':{'python':platform.python_version(),'rdkit':rdBase.rdkitVersion},'datasets':{},'status':'PARTIAL'}
    def save(): (a.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    entries=json.loads(MANIFEST.read_text())['files']
    for name,aid,task in [('CYP3A4',1645841,'regression'),('hERG',588834,'classification')]:
        chosen=sorted([e for e in entries if f'/AID{aid}/' in e['path']],key=lambda e:e['path'])[:2]
        grouped=defaultdict(list);excluded=Counter();raw_n=0
        for e in chosen:
            validate(e);b=(a.source/e['path']).read_bytes()
            if digest(b)!=e['sha256'] or len(b)!=e['bytes']:raise ValueError('Source hash mismatch')
            import io
            for row in csv.DictReader(io.StringIO(b.decode(),newline='')):
                if not row['PUBCHEM_SID'].isdigit():continue
                raw_n+=1
                try:
                    vals,_=endpoint_values(row,aid);m,s=structure(row['PUBCHEM_EXT_DATASOURCE_SMILES']);grouped[s].append((vals,row['PUBCHEM_SID']))
                except ValueError as exc:excluded[str(exc)]+=1
        rows=[]
        for s,rs in sorted(grouped.items()):
            vals=[v for vv,_ in rs for v in vv]
            if (len(set(vals))>1 if task=='classification' else max(vals)-min(vals)>1):excluded['conflicting_structure_measurements']+=len(rs);continue
            m=Chem.MolFromSmiles(s);rows.append((s,m,float(np.median(vals)),keys(m),len(rs)))
        n=len(rows);assert n>=30 and sum(x[4] for x in rows)+sum(excluded.values())==raw_n
        g=np.asarray(connected_groups([x[3] for x in rows]));y=np.asarray([x[2] for x in rows]);X,V=features([x[1] for x in rows]);X=X if task=='regression' else V
        # Pick first structurally/class feasible split, never based on model performance.
        selection=None
        for seed in range(42,52):
            tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(X,y,g))
            feasible=len(tr)>=20 and len(te)>=8 and .1<=len(te)/n<=.35 and not set(g[tr])&set(g[te])
            if task=='classification':feasible=feasible and all(len(set(y[ii]))==2 for ii in [tr,te])
            else:feasible=feasible and all(np.ptp(y[ii])>0 for ii in [tr,te])
            if feasible:selection=(seed,tr,te);break
        if selection is None:raise ValueError('No feasible teaching split')
        seed,tr,te=selection
        # Persist partition before fitting; no change of candidate, seed or partition from test outcomes.
        lock={'scope':report['scope'],'seed':seed,'source_files':[e['path'] for e in chosen],'train':len(tr),'test':len(te),'groups_overlap':0,'ids_sha256':hashlib.sha256('\n'.join(rows[i][0]+'\t'+('train' if i in set(tr) else 'test') for i in range(n)).encode()).hexdigest(),'model':'RF 100 trees, min_samples_leaf=2, seed42; Dummy baseline; no tuning'}
        (a.out/f'{name}_split_lock.json').write_text(json.dumps(lock,indent=2))
        if task=='regression':models={'Dummy':DummyRegressor(strategy='mean'),'RF':RandomForestRegressor(n_estimators=100,min_samples_leaf=2,random_state=42,n_jobs=2)}
        else:models={'Dummy':DummyClassifier(strategy='prior'),'RF':RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=42,n_jobs=2)}
        metrics={};predictions=[]
        for nm,model in models.items():
            model.fit(X[tr],y[tr]);pred,_=scores(model,X[te],task);metrics[nm]=primary_metrics(y[te],pred,task)
            predictions.extend({'model':nm,'compound_id':hashlib.sha256(rows[i][0].encode()).hexdigest()[:20],'observed':float(y[i]),'predicted':float(z),'group_id':g[i]} for i,z in zip(te,pred))
        with (a.out/f'{name}_predictions.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
        report['datasets'][name]={'raw':raw_n,'clean':n,'groups':len(set(g)),'train':len(tr),'test':len(te),'excluded':dict(excluded),'metrics':metrics};save();print(name,raw_n,n,len(tr),len(te),flush=True)
    report['status']='PASS';save()
if __name__=='__main__':main()
