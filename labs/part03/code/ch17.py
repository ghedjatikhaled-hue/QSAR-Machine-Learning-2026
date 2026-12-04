from common import *
A=load('ad_summary.json');U=load('uncertainty.json');out={}
def tanimoto(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=1 or a.shape!=b.shape or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all(): raise ValueError('invalid bits')
    a,b=a.astype(np.int64),b.astype(np.int64)
    c=int(a@b);u=int(a.sum()+b.sum()-c);return c/u if u else None
near('Tanimoto 0.5',tanimoto([1,1,0,1],[1,0,1,1]),.5);near('Tanimoto no uint8 overflow',tanimoto(np.ones(2048),np.ones(2048)),1);check('empty union null',tanimoto([0,0],[0,0]) is None)
try: tanimoto([0.5,1],[1,1])
except ValueError: check('nonbinary input rejected',True)
else: check('nonbinary input rejected',False)
for task,name,k,fun in [('regression','CYP3A4','reg_15',reg),('classification','hERG','cla_15',cla)]:
    t=read(name+'_train_nearest.csv');s=read(name+'_test_nearest.csv');h=read(k+'_holdout.csv');ref=A['tasks'][task];check(name+' training nearest different group',(t.group_id!=t.nearest_group_id).all());cut=float(np.percentile(t.Tanimoto,5));near(name+' cutoff',cut,ref['threshold']);check(name+' saved membership',(s.within_AD==(s.max_Tanimoto>=cut)).all());joined=h.merge(s[['compound_id','within_AD']],on='compound_id',validate='one_to_one');check(name+' exact IDs',len(joined)==len(h)==len(s));near(name+' coverage count',int(joined.within_AD.sum()),ref['n_within']);out[name]={'threshold':cut,'coverage':float(joined.within_AD.mean())}
    for label,part in [('full',joined),('within',joined[joined.within_AD]),('outside',joined[~joined.within_AD])]:
        m=fun(part.response,part.predicted)
        for key,val in m.items():near(name+' '+label+' '+key,val,ref['models'][k][label]['metrics'][key])
o=read('reg_15_oof.csv');q=float(np.percentile(abs(o.observed-o.predicted),95));near('band width',q,U['descriptive_band']['half_width']);h=read('error_band.csv'); covered=(abs(h.response-h.predicted)<=q);check('band coverage',np.array_equal(covered,h.covered));near('covered count',covered.sum(),177);out['band']={'half_width':q,'covered':int(covered.sum()),'n':len(h)}
reliability=read('reliability.csv')
for scope in ['OOF','holdout']:
    for key in ['cla_15','cla_01']:
        h=read(key+('_oof.csv' if scope=='OOF' else '_holdout.csv'));y=h.observed if scope=='OOF' else h.response; p=h.predicted;near(scope+'/'+key+' Brier',float(np.mean((p-y)**2)),U['reliability']['results'][scope][key]['Brier']);bins=reliability[(reliability.scope==scope)&(reliability.candidate_id==key)];check('ten bins '+scope+key,len(bins)==10)
        for b in bins.itertuples():
            mask=(p>=b.left)&((p<=b.right) if b.right_inclusive else (p<b.right));near(scope+key+str(b.bin)+' n',mask.sum(),b.n)
            if b.n:near(scope+key+str(b.bin)+' mean',float(p[mask].mean()),b.mean_score);near(scope+key+str(b.bin)+' prevalence',float(y[mask].mean()),b.fraction_positive)
write('ch17',out)
