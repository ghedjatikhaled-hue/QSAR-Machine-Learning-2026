from common import *
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
rng=np.random.default_rng(42); X=rng.normal(size=(120,3)); y=(X[:,0]+.4*X[:,1]+rng.normal(scale=.4,size=120)>1.0).astype(int); G=np.repeat(np.arange(30),4)
a,b=next(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(X,y,G));check('synthetic split both classes',len(set(y[a]))==len(set(y[b]))==2 and not set(G[a])&set(G[b])); toy={}
models={'dummy':DummyClassifier(strategy='prior'),'logistic':make_pipeline(StandardScaler(),LogisticRegression()),'balanced_logistic':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced')),'RF':RandomForestClassifier(n_estimators=20,class_weight='balanced',random_state=42,n_jobs=2),'SVC_score':make_pipeline(StandardScaler(),SVC(C=1.,class_weight='balanced'))}
for k,m in models.items():
    m.fit(X[a],y[a]); p=m.decision_function(X[b]) if k=='SVC_score' else m.predict_proba(X[b])[:,list(m.classes_).index(1)]; val=ap(y[b],p);near(k+' AP independent',val,average_precision_score(y[b],p));toy[k]={'AP':val,'score_not_probability':k=='SVC_score'}
d=read('candidate_summary.csv'); d=d[d.task=='classification'];check('21 archived candidates',len(d)==21);check('expected winner',d.loc[d.mean_AP.idxmax(),'candidate_id']=='cla_15');h=read('cla_15_holdout.csv');near('57 historical positives',h.response.sum(),57)
write('ch13',{'synthetic_validation_only':toy,'synthetic_fits':len(models),'historical_best_by_model_rep':[{'model':k[0],'representation':k[1],'mean_AP':float(v)} for k,v in d.groupby(['model','representation']).mean_AP.max().items()]})
