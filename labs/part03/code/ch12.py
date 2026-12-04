from common import *
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
rng=np.random.default_rng(42); X=rng.normal(size=(60,4)); y=2*X[:,0]-X[:,1]+.2*rng.normal(size=60); G=np.repeat(np.arange(15),4)
# All fits below are synthetic demonstrations, not research.
models={'dummy':DummyRegressor(),'linear':make_pipeline(StandardScaler(),LinearRegression()),'ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)), 'lasso':make_pipeline(StandardScaler(),Lasso(alpha=.1)), 'PLS':PLSRegression(n_components=2), 'RF':RandomForestRegressor(n_estimators=20,random_state=42,n_jobs=2,min_samples_leaf=3),'SVR':make_pipeline(StandardScaler(),SVR(C=1,epsilon=.1)), 'GB':GradientBoostingRegressor(n_estimators=30,random_state=42,max_depth=2)}
a,b=next(GroupKFold(3).split(X,y,G)); check('synthetic group separation',not set(G[a])&set(G[b])); toy={}
for k,m in models.items():
    m.fit(X[a],y[a]); p=np.asarray(m.predict(X[b])).reshape(-1);check(k+' synthetic predictions finite',np.isfinite(p).all() and len(p)==len(b));toy[k]=reg(y[b],p)
d=read('candidate_summary.csv'); d=d[d.task=='regression'];check('23 archived candidates',len(d)==23);check('expected winner',d.loc[d.mean_MAE.idxmin(),'candidate_id']=='reg_15')
res=d.groupby(['model','representation']).mean_MAE.min();write('ch12',{'synthetic_validation_only':toy,'synthetic_fits':len(models),'historical_best_by_model_rep':[{'model':k[0],'representation':k[1],'mean_MAE':float(v)} for k,v in res.items()]})
