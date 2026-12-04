"""Educational calculations and separately scoped real hERG confusion matrix."""
import json
import numpy as np
from common import OUTPUT, plt, savefig, write_json

def main():
    x=np.array([1.,2.,3.,4.]); y=np.array([2.,3.,5.,6.]); xc=x-x.mean(); yc=y-y.mean(); slope=np.dot(xc,yc)/np.dot(xc,xc); intercept=y.mean()-slope*x.mean(); pred=intercept+slope*x; e=y-pred
    toy={'mean':float(y.mean()),'median':float(np.median(y)),'var_ddof0':float(y.var()),'var_ddof1':float(y.var(ddof=1)),'pearson':float(np.corrcoef(x,y)[0,1]),'slope':float(slope),'intercept':float(intercept),'predicted':pred.tolist(),'residuals':e.tolist(),'MAE':float(abs(e).mean()),'RMSE':float(np.sqrt(np.mean(e**2))),'R2':float(1-np.sum(e**2)/np.sum(yc**2))}
    assert np.allclose([toy['mean'],toy['median'],toy['var_ddof0'],toy['var_ddof1'],toy['slope'],toy['intercept'],toy['MAE'],toy['RMSE'],toy['R2']],[4,4,2.5,10/3,1.4,.5,.2,np.sqrt(.05),.98])
    raw=json.loads((OUTPUT/'ch01_verified_metrics.json').read_text())['results']['cla_15']; tn,fp,fn,tp=(raw[k] for k in ('TN','FP','FN','TP')); n=tn+fp+fn+tp
    real={'n':n,'TN':tn,'FP':fp,'FN':fn,'TP':tp,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'balanced_accuracy':(tp/(tp+fn)+tn/(tn+fp))/2,'accuracy':(tp+tn)/n,'always_inactive_accuracy':(tn+fp)/n}
    assert (tn,fp,fn,tp)==(485,56,16,41)
    write_json('ch03_statistics.json',{'synthetic':toy,'archived_real_herg':real})
    fig,ax=plt.subplots(figsize=(5.6,3)); values=np.array([2,3,4,4,5,5,6,6,7,7,8,30]); ax.hist(values,bins=np.arange(0,33,3),color='#bbbbbb',edgecolor='black'); ax.set(xlabel='Synthetic value',ylabel='Count'); ax.axvline(np.mean(values),color='black',ls='--',label='Mean'); ax.axvline(np.median(values),color='black',ls=':',label='Median'); ax.legend(frameon=False); savefig(fig,'Figure_03_01_distribution')
    fig,ax=plt.subplots(figsize=(5,3.5)); ax.scatter(x,y,facecolors='white',edgecolors='black',s=55,label='Synthetic data'); ax.plot(x,pred,color='black',label='Least squares'); ax.set(xlabel='x',ylabel='y'); ax.legend(frameon=False); savefig(fig,'Figure_03_02_linear')
    fig,ax=plt.subplots(figsize=(4.5,3.8)); matrix=np.array([[tn,fp],[fn,tp]]); ax.imshow(matrix,cmap='Greys',vmin=0,vmax=matrix.max(),aspect='equal'); ax.set_xticks([0,1],['Inactive','Inhibitor']); ax.set_yticks([0,1],['Inactive','Inhibitor']); ax.set(xlabel='Predicted class',ylabel='Observed class');
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{matrix[i,j]}',ha='center',va='center',color='white' if matrix[i,j]>.5*matrix.max() else 'black',fontsize=16)
    savefig(fig,'Figure_03_03_herg_confusion')
    x=np.linspace(-1,1,9); y=1-x*x+np.array([.09,-.08,.06,-.04,.03,-.05,.08,-.06,.07]); grid=np.linspace(-1,1,200); fig,ax=plt.subplots(figsize=(5.6,3.4)); ax.scatter(x,y,facecolors='white',edgecolors='black',s=35,zorder=4,label='Synthetic data')
    for degree,ls in [(1,':'),(2,'-'),(8,'--')]: ax.plot(grid,np.polyval(np.polyfit(x,y,degree),grid),color='black',ls=ls,label=f'Degree {degree}')
    ax.set(xlabel='x',ylabel='y'); ax.legend(frameon=False,fontsize=8); savefig(fig,'Figure_03_04_complexity')
    print('PASS: synthetic statistics and real hERG confusion arithmetic')
if __name__=='__main__': main()
