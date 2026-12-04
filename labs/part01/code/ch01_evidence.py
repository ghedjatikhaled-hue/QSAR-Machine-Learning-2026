"""Recalculate the published-in-manuscript metrics from private, frozen 04A predictions; no fitting."""
import argparse, zipfile, hashlib, io, json
import numpy as np
import pandas as pd
from common import plt, savefig, write_json
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
EXPECTED='fc7708460e853bb29097c9b63a9b4c73c7fdd5643428f07cf4f5dd04b687a2cc'
P='QSAR_Batch_04A/replay/03B/'
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--archive',required=True); args=parser.parse_args()
    with open(args.archive,'rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=EXPECTED: raise ValueError('Unexpected 04A archive hash')
    results={}
    with zipfile.ZipFile(args.archive) as z:
        m=json.loads(z.read(P+'03B_Holdout_Metrics.json'))['results']
        for task, ids in [('regression',['reg_15','reg_01']),('classification',['cla_15','cla_01'])]:
            for cid in ids:
                df=pd.read_csv(io.BytesIO(z.read(P+'predictions/'+cid+'_holdout_evaluated.csv')),float_precision='round_trip')
                assert df.compound_id.is_unique and len(df)==(185 if task=='regression' else 598)
                y=df.response.to_numpy(); pred=df.predicted.to_numpy()
                if task=='regression':
                    e=y-pred; d={'MAE':float(np.abs(e).mean()),'RMSE':float(np.sqrt(np.mean(e**2))),'R2':float(1-np.sum(e**2)/np.sum((y-y.mean())**2))}
                else:
                    d={'AP':float(average_precision_score(y,pred)),'ROC_AUC':float(roc_auc_score(y,pred)),'Brier':float(brier_score_loss(y,pred))}
                    if cid=='cla_15':
                        c=(pred>=.5).astype(int); assert np.array_equal(c,df.predicted_class.to_numpy())
                        d.update(TN=int(((y==0)&(c==0)).sum()),FP=int(((y==0)&(c==1)).sum()),FN=int(((y==1)&(c==0)).sum()),TP=int(((y==1)&(c==1)).sum()))
                ref=next(a['metrics'] for a in m[task]['models'] if a['candidate_id']==cid)
                assert all(abs(v-ref[k])<=1e-8 for k,v in d.items()),(cid,d,ref)
                results[cid]=d
                if cid=='reg_15':
                    fig,ax=plt.subplots(figsize=(5,4)); ax.scatter(y,pred,s=14,facecolors='white',edgecolors='black',linewidth=.65,alpha=.8)
                    lo=min(y.min(),pred.min())-.1; hi=max(y.max(),pred.max())+.1
                    ax.plot([lo,hi],[lo,hi],color='black',linestyle='--',linewidth=1,label='Identity')
                    ax.set(xlabel='Observed pAC50',ylabel='Predicted pAC50',xlim=(lo,hi),ylim=(lo,hi)); ax.legend(frameon=False); ax.set_aspect('equal',adjustable='box')
                    ax.text(.03,.97,f'n = {len(y)}\nMAE = {d["MAE"]:.3f}\nR² = {d["R2"]:.3f}',transform=ax.transAxes,va='top',bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
                    savefig(fig,'Figure_01_02_cyp_holdout')
    write_json('ch01_verified_metrics.json',{'scope':'04A archived same-source holdout; no training','archive_sha256':digest,'results':results})
    fig,ax=plt.subplots(figsize=(7.2,2.3)); ax.axis('off'); labels=['Endpoint\n& source','Curation\n& features','Grouped split\n& train','Locked\nholdout','Domain\n& report']
    for i,label in enumerate(labels):
        x=.01+i*.20; ax.add_patch(FancyBboxPatch((x,.39),.18,.26,boxstyle='round,pad=.008',facecolor='#efefef',edgecolor='black',linewidth=1)); ax.text(x+.09,.52,label,ha='center',va='center',fontsize=9)
        if i<4: ax.annotate('',xy=(x+.20,.52),xytext=(x+.18,.52),arrowprops={'arrowstyle':'->','color':'black'})
    ax.set_xlim(0,1); ax.set_ylim(.25,.8); savefig(fig,'Figure_01_01_workflow')
    print('PASS: four archived model metric sets; no model fitting')
if __name__=='__main__': main()
