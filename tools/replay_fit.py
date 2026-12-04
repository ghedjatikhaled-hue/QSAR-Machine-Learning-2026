"""Source-only historical main-model replay, gated on exact 02A/03A inputs.
Does not reproduce 03C or use stored Joblib models. Original MIT code.
"""
import argparse,hashlib,json,sys,platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent/'replay'))
from estimators import estimator,scores,primary_metrics,canonical

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,j):
    with p.open('x',encoding='utf-8') as f:json.dump(j,f,indent=2,allow_nan=False)
def view(a,c):
    if c['representation']=='baseline':return np.zeros((len(a['ids']),1))
    return a['descriptors'] if c['representation']=='six_descriptors' else a['X']
def select(candidates,means,task,protocol):
    best=(min if task=='regression' else max)(means.values());ties=[c for c in candidates if abs(means[c['candidate_id']]-best)<=.0001]
    order=protocol['regression_models' if task=='regression' else 'classification_models']['tie_order']
    ties.sort(key=lambda c:(order.index(c['model']),{'baseline':-1,'six_descriptors':0,'Morgan2048':1}[c['representation']],canonical(c['params'])))
    return ties[0]
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    # Fail closed on missing or incomplete preparation; preserve training/test provenance.
    prepared=a.prepared.resolve();report=json.loads((prepared/'preparation_report.json').read_text());
    if report['status']!='LOCKED_INPUTS_MATCH_NO_FIT' or not all(c['pass'] for c in report['checks']):raise SystemExit('STOP: preparation did not match frozen inputs')
    expected_packages={k:v for k,v in (s.strip().split('==') for s in (ROOT/'environment/requirements-reference-04A.txt').read_text().splitlines() if s.strip())}
    mismatches={k:[v,version(k)] for k,v in expected_packages.items() if version(k)!=v}
    if mismatches or platform.python_version()!='3.12.16':raise SystemExit('STOP: reference environment required for historical fit')
    cfg=ROOT/'data/replay';protocol=json.loads((cfg/'protocol.json').read_text());grid=json.loads((cfg/'candidate_grid.json').read_text());reference=json.loads((cfg/'reference_metrics.json').read_text());assert len(grid)==44
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);artifacts={x['path']:x['sha256'] for x in report['artifacts']};results={};models={};training={};fit_count=0
    def verify(rel):
        q=prepared/rel
        if sha(q)!=artifacts[rel]:raise ValueError('Changed prepared artifact '+rel)
        return q
    # CV and final fits only read training matrices/split membership, not sealed arrays.
    for task,name in [('regression','CYP3A4'),('classification','hERG')]:
        tr=dict(np.load(verify('training/'+name+'/features.npz'),allow_pickle=False));cv=pd.read_csv(verify('splits/'+name+'_cv.csv'));split=pd.read_csv(verify('splits/'+name+'_split.csv'));y=tr['y'];ids=tr['ids'];groups=tr['groups']
        assert set(ids)==set(split[split.split=='train'].compound_id) and not set(groups)&set(split[split.split=='test'].group_id)
        lookup={v:i for i,v in enumerate(ids)};folds=[]
        for f in range(5):
            ft=cv[cv.fold==f];i=np.array([lookup[v] for v in ft[ft.role=='fit'].compound_id]);j=np.array([lookup[v] for v in ft[ft.role=='validation'].compound_id]);assert not set(groups[i])&set(groups[j]) and len(i)+len(j)==len(ids)
            folds.append((i,j))
        assert np.array_equal(np.sort(np.concatenate([j for i,j in folds])),np.arange(len(ids)))
        cand=[c for c in grid if c['task']==task];means={};cvrows=[]
        for c in cand:
            x=view(tr,c);values=[];oof=np.empty(len(y))
            for fold,(i,j) in enumerate(folds):
                model=estimator(c);model.fit(x[i],y[i]);fit_count+=1;pred,_=scores(model,x[j],task);value=float(mean_absolute_error(y[j],pred) if task=='regression' else average_precision_score(y[j],pred));values.append(value);oof[j]=pred
                cvrows.append({'candidate_id':c['candidate_id'],'fold':fold,'primary_metric':value})
            means[c['candidate_id']]=float(np.mean(values));pd.DataFrame({'compound_id':ids,'observed':y,'predicted':oof}).to_csv(out/(c['candidate_id']+'_OOF.csv'),index=False)
            print(c['candidate_id'],means[c['candidate_id']],flush=True)
        pd.DataFrame(cvrows).to_csv(out/(name+'_CV.csv'),index=False)
        winner=select(cand,means,task,protocol);base=next(c for c in cand if c['representation']=='baseline');results[task]={'selected':winner['candidate_id'],'means':means,'baseline':base['candidate_id']}
        if winner['candidate_id']!=reference[task]['winner']:save(out/'STOP_selection.json',results);raise SystemExit('STOP: winner differs; no holdout opened')
        training[task]=tr;models[task]=(name,[(c,estimator(c)) for c in [winner,base] if c['candidate_id'] in {winner['candidate_id'],base['candidate_id']}])
    assert fit_count==220
    for task,(name,pairs) in models.items():
        tr=training[task]
        for c,m in pairs:m.fit(view(tr,c),tr['y']);fit_count+=1
    # Lock both selections and refits before reading sealed labels. In-memory models not serialized.
    save(out/'pre_test_lock.json',{'scope':'HISTORICAL_MAIN_REPLAY','selection':results,'fit_count':fit_count,'threshold':.5,'prepared_report_sha256':sha(prepared/'preparation_report.json'),'reference_environment_matched':True})
    metrics={};comparisons=[]
    for task,(name,pairs) in models.items():
        te=dict(np.load(verify('sealed/'+name+'/features.npz'),allow_pickle=False));assert not set(te['ids'])&set(training[task]['ids']) and not set(te['groups'])&set(training[task]['groups']);metrics[task]={}
        for c,m in pairs:
            pred,_=scores(m,view(te,c),task);v=primary_metrics(te['y'],pred,task);cid=c['candidate_id'];metrics[task][cid]=v
            pd.DataFrame({'compound_id':te['ids'],'observed':te['y'],'predicted':pred}).to_csv(out/(cid+'_holdout.csv'),index=False)
            for k,ref in reference[task]['metrics'][cid].items():
                if isinstance(ref,(int,float)):ok=abs(v[k]-ref)<=1e-8
                else:ok=v[k]==ref
                comparisons.append({'model':cid,'metric':k,'expected':ref,'observed':v[k],'pass':bool(ok)})
    result={'scope':'MAIN_03B_REPLAY_ONLY_NOT_FULL_03C','fits':fit_count,'metrics':metrics,'comparisons':comparisons,'status':'PASS' if all(x['pass'] for x in comparisons) else 'MISMATCH'};save(out/'result.json',result);print(result['status']);return 0 if result['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
