from common import *
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest,f_regression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
# Recalculate main selection scores for all 44 historical candidates from OOF.
d=read('candidate_summary.csv'); cv=read('cv_results.csv');check('44 candidates / 220 folds',len(d)==44 and len(cv)==220); out=[]
for rec in d.itertuples():
    k=rec.candidate_id; o=read(k+'_oof.csv'); name='CYP3A4' if rec.task=='regression' else 'hERG'; c=read(name+'_cv.csv');check(k+' OOF IDs unique',o.compound_id.is_unique); vals=[]
    for fold,f in o.groupby('fold'):
        ref=c[(c.fold==fold)&(c.role=='validation')];check(k+f'/{fold} validation membership',set(f.compound_id)==set(ref.compound_id));v=reg(f.observed,f.predicted)['MAE'] if rec.task=='regression' else ap(f.observed,f.predicted); expected=cv[(cv.candidate_id==k)&(cv.fold==fold)].iloc[0]['MAE' if rec.task=='regression' else 'AP'];near(k+f'/{fold} score',v,expected);vals.append(v)
    m=float(np.mean(vals));near(k+' mean',m,rec.mean_MAE if rec.task=='regression' else rec.mean_AP);out.append({'candidate':k,'task':rec.task,'mean':m,'folds':vals})
# Reapply predeclared tie rule (all candidates within absolute tolerance of numeric best).
proto=load('protocol.json'); selected={}
for task,col,mode in [('regression','mean_MAE','min'),('classification','mean_AP','max')]:
    t=d[d.task==task].copy(); best=t[col].min() if mode=='min' else t[col].max(); subset=t[(t[col]-best).abs()<=proto['CV']['tie_absolute_tolerance']]; order=proto[task+'_models']['tie_order']; sorted_rows=sorted(subset.itertuples(),key=lambda q:(order.index(q.model),0 if q.representation in ['six_descriptors','baseline'] else 1,q.params_JSON)); selected[task]=sorted_rows[0].candidate_id;check(task+' historical selection',selected[task]==('reg_15' if task=='regression' else 'cla_15'))
# Synthetic Nested CV; never fitted on any archived data.
rng=np.random.default_rng(42); X=rng.normal(size=(60,5)); y=2*X[:,0]+.2*rng.normal(size=60); G=np.repeat(np.arange(15),4); toy=[]
for k,(a,b) in enumerate(GroupKFold(3).split(X,y,G)):
    check(f'outer {k} groups disjoint',not set(G[a])&set(G[b]));inner=list(GroupKFold(3).split(X[a],y[a],G[a]));check(f'inner {k} groups disjoint',all(not set(G[a][i])&set(G[a][j]) for i,j in inner))
    pipe=Pipeline([('scale',StandardScaler()),('select',SelectKBest(f_regression)),('model',Ridge())]); srch=GridSearchCV(pipe,{'select__k':[2,5],'model__alpha':[.1,1.,10.]},cv=inner,scoring='neg_mean_absolute_error',error_score='raise',n_jobs=1);srch.fit(X[a],y[a]);near(f'outer {k} fitted scaler',srch.best_estimator_['scale'].mean_,X[a].mean(0));toy.append({'fold':k,'params':srch.best_params_,'MAE':reg(y[b],srch.predict(X[b]))['MAE']})
write('ch15',{'historical_candidates':out,'selected':selected,'synthetic_nested_only':toy,'synthetic_fits':3*(6*3+1)})
