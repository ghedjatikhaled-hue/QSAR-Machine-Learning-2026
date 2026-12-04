"""Independent synthetic teaching example; no measured activity or historical model."""
import argparse, json
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, average_precision_score

p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
# Artificial labels only. Group by synthetic series, not an actual scaffold benchmark.
rows=[]
for i,core in enumerate(['C','CO','CN','CC(=O)O','c1ccccc1','c1ccncc1','C1CCCCC1','C1CCNCC1']):
    for j,tail in enumerate(['C','CC','CCC','CCCC','CCCCC','CCCCCC']):
        s=core+tail; m=Chem.MolFromSmiles(s)
        if m is None: raise ValueError(s)
        rows.append((Chem.MolToSmiles(m),i,j,[Descriptors.MolWt(m),Descriptors.MolLogP(m),rdMolDescriptors.CalcTPSA(m)]))
# Keep duplicate structures in one group; discard duplicates in this small toy dataset.
uniq={}
for r in rows: uniq.setdefault(r[0],r)
rows=list(uniq.values()); X=np.array([r[3] for r in rows]); g=np.array([r[1] for r in rows]); j=np.array([r[2] for r in rows]); y=2+0.01*X[:,0]+0.1*j; c=(j%3==0).astype(int)
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(X,y,g))
assert not set(g[tr])&set(g[te]) and len(set(c[te]))==2 and len(set(c[tr]))==2
results={}
for name,model,target,metric in [('dummy_reg',DummyRegressor(),y,'MAE'),('rf_reg',RandomForestRegressor(n_estimators=40,random_state=42,n_jobs=1),y,'MAE'),('dummy_cla',DummyClassifier(strategy='prior'),c,'AP'),('rf_cla',RandomForestClassifier(n_estimators=40,random_state=42,n_jobs=1),c,'AP')]:
    model.fit(X[tr],target[tr]); pred=model.predict(X[te]) if metric=='MAE' else model.predict_proba(X[te])[:,1]; results[name]={metric:float(mean_absolute_error(target[te],pred) if metric=='MAE' else average_precision_score(target[te],pred))}
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('x',encoding='utf-8') as f: json.dump({'scope':'SYNTHETIC_TEACHING_NOT_BIOACTIVITY','n':len(rows),'train':len(tr),'test':len(te),'group_overlap':0,'metrics':results},f,indent=2)
print('PASS: independent synthetic example')
