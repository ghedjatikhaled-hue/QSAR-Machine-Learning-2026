from common import *
from collections import Counter
from sklearn.model_selection import GroupShuffleSplit
out={}
for name in ('CYP3A4','hERG'):
    s=read(name+'_split.csv'); c=read(name+'_cv.csv'); tr=s[s.split=='train']; te=s[s.split=='test']; ref=load('split_summary.json')['datasets'][name]
    check(name+' unique IDs',s.compound_id.is_unique)
    check(name+' group disjoint',not set(tr.group_id)&set(te.group_id))
    near(name+' count train',len(tr),ref['train']['n']); near(name+' count test',len(te),ref['test']['n'])
    near(name+' test groups',te.group_id.nunique(),ref['test']['groups'])
    if 'development_only' in s: check(name+' historical policy',not te.development_only.any())
    seen=[]; folds=[]; mp=s.set_index('compound_id').group_id
    for k,f in c.groupby('fold'):
        a=f[f.role=='fit']; b=f[f.role=='validation']; check(f'{name}/{k} group and id separation',not set(a.group_id)&set(b.group_id) and not set(a.compound_id)&set(b.compound_id));check(f'{name}/{k} complete unique',f.compound_id.is_unique and set(f.compound_id)==set(tr.compound_id));check(f'{name}/{k} group mapping',all(f.group_id==f.compound_id.map(mp)))
        seen.extend(b.compound_id);folds.append({'fold':int(k),'n':len(b),'max_group':int(b.group_id.value_counts().max())})
    check(name+' OOF once',Counter(seen)==Counter(tr.compound_id));check(name+' 5 folds',len(folds)==5)
    out[name]={'train':len(tr),'test':len(te),'test_groups':int(te.group_id.nunique()),'largest_test_group':int(te.group_id.value_counts().max()),'folds':folds}
G=np.array(['A','A','B','B','C','D']); X=np.arange(len(G)).reshape(-1,1); a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(X,groups=G));check('synthetic group separation',not set(G[a])&set(G[b]));check('synthetic intentional overlap detected',bool(set(G[[0]])&set(G[[1]])))
write('ch11',out)
