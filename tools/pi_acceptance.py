"""Versioned numerical acceptance for saved PI outputs. No fit, prediction or raw-data edits.
The author's approved tolerance is absolute 1e-8, not a biological significance threshold.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ATOL=1e-8
COLS=['mean_importance','SD_across_fold_means_ddof0']+[f'fold_{i}_mean' for i in range(5)]
LABELS={-1:'negative',0:'near_zero',1:'positive'}
def require(ok,msg):
    if not bool(ok):raise ValueError(msg)
def counts(a):return {v:int(np.sum(a==k)) for k,v in LABELS.items()}
def check_task(ref,observed,n):
    a=pd.DataFrame(ref).sort_values('feature_index');b=observed.sort_values('feature_index')
    require(len(a)==len(b)==n and a.feature_index.is_unique and b.feature_index.is_unique,'feature coverage/uniqueness')
    require(np.array_equal(a.feature_index.to_numpy(),b.feature_index.to_numpy()) and a.feature.tolist()==b.feature.tolist(),'feature identity')
    x=a[COLS].to_numpy(dtype=float);y=b[COLS].to_numpy(dtype=float)
    require(np.isfinite(x).all() and np.isfinite(y).all(),'nonfinite PI')
    delta=np.abs(x-y);require((delta<=ATOL).all(),'per-feature absolute tolerance exceeded')
    old=np.sign(x[:,0]);new=np.sign(y[:,0]);changed=old!=new
    require((np.abs(x[changed,0])<=ATOL).all() and (np.abs(y[changed,0])<=ATOL).all(),'sign change outside near-zero band')
    def stable(v):return np.where(v>ATOL,1,np.where(v< -ATOL,-1,0))
    s,t=stable(x[:,0]),stable(y[:,0]);require(np.array_equal(s,t),'stable category mismatch per feature')
    return {'features':n,'numeric_comparisons':int(delta.size),'max_absolute_difference':float(delta.max()),'max_mean_difference':float(delta[:,0].max()),'sign_changed_feature_indices':[int(v) for v in a.feature_index.to_numpy()[changed]],'max_changed_mean_magnitude':float(np.max(np.abs(np.r_[x[changed,0],y[changed,0]]))) if changed.any() else 0.0,'exact_sign_counts_original':counts(old),'exact_sign_counts_observed':counts(new),'stable_counts_original':counts(s),'stable_counts_observed':counts(t)}
def verify(out):
    cfg=json.loads((out/'config/pi_reference_features.json').read_text());require(cfg['atol']==ATOL,'tolerance changed');report={}
    for task,n in [('regression',2048),('classification',6)]:
        obs=pd.read_csv(out/f'interpretation/{task}_importance.csv',float_precision='round_trip',keep_default_na=False);report[task]=check_task(cfg['tasks'][task]['features'],obs,n)
    return {'status':'PASS','policy':'AUTHOR_APPROVED_R6_ABSOLUTE_1E-8_V1','atol':ATOL,'source_archive_sha256':cfg['source_archive_sha256'],'tasks':report,'research_fits':0,'interpretation':'Numerical stability only, not significance or biological irrelevance.'}
