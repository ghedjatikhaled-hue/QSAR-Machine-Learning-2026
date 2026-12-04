from common import *
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance
S=load('interpretation.json');out={}
for task,k,n in [('regression','reg',2048),('classification','cla',6)]:
    d=read(k+'_importance.csv');check(task+' feature count',len(d)==n);a=d[[f'fold_{i}_mean' for i in range(5)]].to_numpy();near(task+' fold means',a.mean(1),d.mean_importance.to_numpy());near(task+' fold SD',a.std(1,ddof=0),d.SD_across_fold_means_ddof0.to_numpy());near(task+' negative count',int((d.mean_importance<0).sum()),S['tasks'][task]['negative_mean_features']);near(task+' zero count',int((d.mean_importance==0).sum()),S['tasks'][task]['zero_mean_features']);out[task]={'top_feature':str(d.iloc[d.mean_importance.idxmax()].feature),'top_mean':float(d.mean_importance.max()),'n':len(d)}
# synthetic example only
rng=np.random.default_rng(42);X=rng.normal(size=(60,2));y=3*X[:,0]+.1*rng.normal(size=60);m=LinearRegression().fit(X[:40],y[:40]);res=permutation_importance(m,X[40:],y[40:],scoring='neg_mean_absolute_error',n_repeats=5,random_state=42);check('synthetic first feature larger',res.importances_mean[0]>res.importances_mean[1]);near('illustrative additive attribution',1+6-2,5);check('SHAP not run historically',S['SHAP']['status'].startswith('NOT_RUN'));write('ch18',{'historical_importance':out,'synthetic_importance':res.importances_mean.tolist(),'synthetic_fits':1,'SHAP':'conceptual only, not executed'})
