"""Retrospective ranking of already evaluated hERG holdout; no new predictions."""
from pathlib import Path
import json, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def prepare(frame):
    cols=['compound_id','group_id','max_Tanimoto','within_AD','predicted']
    d=frame[cols].copy()
    if d.compound_id.isna().any() or d.compound_id.duplicated().any():
        raise ValueError('invalid or duplicate IDs')
    if not np.isfinite(d[['max_Tanimoto','predicted']].to_numpy()).all():
        raise ValueError('non-finite score')
    if not d[['max_Tanimoto','predicted']].apply(lambda c:c.between(0,1)).all().all():
        raise ValueError('score out of range')
    if not d.within_AD.isin([True,False]).all(): raise ValueError('invalid AD flag')
    return d.sort_values(['predicted','compound_id'],ascending=[False,True]).reset_index(drop=True)

def summarize(ranked, truth, k):
    if not 0<k<=len(ranked):raise ValueError('invalid k')
    j=ranked.merge(truth,on='compound_id',validate='one_to_one',sort=False)
    assert len(j)==len(ranked) and j.response.isin([0,1]).all()
    a=int(j.response.sum()); h=int(j.response.iloc[:k].sum())
    if a==0:raise ValueError('no positives; enrichment undefined')
    cutoff=float(j.predicted.iloc[k-1]); ties=int((j.predicted==cutoff).sum())
    return {'n':len(j),'positives':a,'k':k,'hits':h,'precision_at_k':h/k,
            'recall_at_k':h/a,'EF_at_k':(h/k)/(a/len(j)),
            'boundary_score':cutoff,'boundary_tie_size':ties,
            'inside_AD_in_top_k':int(j.within_AD.iloc[:k].sum()),
            'distinct_groups_top_k':int(j.group_id.iloc[:k].nunique())}

def main():
    e=ROOT/'evidence'; r=ROOT/'results'; r.mkdir(exist_ok=True)
    # read scores and AD only before the retrospective join to historical labels
    f=e/'AD_hERG.csv'
    d=pd.read_csv(f,usecols=['compound_id','group_id','max_Tanimoto','within_AD','predicted'],float_precision='round_trip')
    ranked=prepare(d); ranked.insert(0,'rank',np.arange(1,len(ranked)+1))
    ranked.to_csv(r/'ch19_ranked_scores.csv',index=False)
    truth=pd.read_csv(f,usecols=['compound_id','response'])
    rows=[summarize(ranked,truth,k) for k in [20,50,100]]
    # illustrative retrospective diagnostic, not independent evidence or a new screen
    result={'scope':'KNOWN_HOLDOUT_RETROSPECTIVE_ONLY','tie_rule':'score descending then compound_id ascending; no use of labels','new_model_fits':0,'new_predictions':0,'rows':rows}
    (r/'ch19.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    # reject duplicate and nonfinite inputs
    for bad in [pd.concat([d,d.iloc[:1]],ignore_index=True), d.assign(predicted=np.nan)]:
        try:prepare(bad)
        except ValueError:pass
        else:raise AssertionError('bad input accepted')
    return result
if __name__=='__main__':main()
