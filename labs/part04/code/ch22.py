"""Recalculate archived test metrics, compare to 04A, never fit or deserialize models."""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score, confusion_matrix, brier_score_loss, balanced_accuracy_score, f1_score
ROOT=Path(__file__).resolve().parents[1]

def divide(a,b):return a/b if b else None

def compute(d,task):
    assert d.compound_id.is_unique and not d.compound_id.isna().any()
    y=d.response.to_numpy();p=d.predicted.to_numpy();assert np.isfinite(y).all() and np.isfinite(p).all()
    if task=='regression':
        assert len(y)>1 and np.ptp(y)>0
        return {'MAE':float(mean_absolute_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':float(r2_score(y,p))}
    assert set(y)=={0,1} and ((p>=0)&(p<=1)).all()
    pred=(p>=0.5).astype(int);assert np.array_equal(pred,d.predicted_class)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    den=float(np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return {'AP':float(average_precision_score(y,p)),'ROC_AUC':float(roc_auc_score(y,p)),'Brier':float(brier_score_loss(y,p)), 'balanced_accuracy':float(balanced_accuracy_score(y,pred)), 'precision':divide(tp,tp+fp),'recall':divide(tp,tp+fn),'F1':float(f1_score(y,pred,zero_division=0)),'MCC':divide(tp*tn-fp*fn,den),'TN':tn,'FP':fp,'FN':fn,'TP':tp,'prevalence':float(y.mean())}

def main():
    e=ROOT/'evidence';orig=json.loads((e/'metrics.json').read_text())['results'];allres={};count=0;maxerr=0.
    grid=pd.read_csv(e/'candidate_summary.csv',float_precision='round_trip'); assert len(grid)==44 and grid.candidate_id.is_unique
    for task,expected,chosen in [('regression',23,'reg_15'),('classification',21,'cla_15')]:
        gg=grid[grid.task==task];assert len(gg)==expected
        # check chosen is numerically optimal or within frozen absolute tie tolerance
        s='mean_MAE' if task=='regression' else 'mean_AP';best=gg[s].min() if task=='regression' else gg[s].max()
        observed=float(gg.loc[gg.candidate_id==chosen,s].iloc[0]);assert abs(observed-best)<=1e-4
        reference=None
        for m in orig[task]['models']:
            id=m['candidate_id'];d=pd.read_csv(e/f'{id}_holdout.csv',float_precision='round_trip')
            assert len(d)==orig[task]['n_test']
            truth=d.set_index('compound_id')[['group_id','response']].sort_index()
            if reference is None:reference=truth
            else:pd.testing.assert_frame_equal(reference,truth)
            metrics=compute(d,task)
            for k,v in metrics.items():
                old=m['metrics'][k];count+=1
                if old is None:assert v is None
                else:assert v is not None;err=abs(v-old);assert err<=1e-8,(id,k,err);maxerr=max(err,maxerr)
            allres[id]=metrics
    result={'scope':'ARCHIVED_KNOWN_HOLDOUT_METRIC_RECALCULATION','metrics':allres,'metrics_compared':count,'max_absolute_error':maxerr,'grid_checked':44,'new_model_fits':0,'new_predictions':0}
    (ROOT/'results/ch22.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
