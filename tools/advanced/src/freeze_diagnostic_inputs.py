"""Freeze each secondary path before its first fit; no alteration of Y/primary freeze."""
import sys,json
from cutils import *
mode=sys.argv[1]
if mode=='importance':
 dest=R/'provenance/importance_input_freeze.json';paths=list((R/'training_inputs').rglob('*'))+list((R/'interpretation/reference').glob('*'))+[R/'src'/n for n in ['importance.py','run_importance.py','importance_summary.py','cutils.py','legacy_common.py']]+[R/'config'/n for n in ['candidate_grid.json','training_cv_reference.json','execution_policy_03C.json']]
 extra={}
elif mode=='random':
 dest=R/'provenance/random_input_freeze.json';paths=list((R/'random/train_inputs').rglob('*'))+[R/'random/split_preflight.json']+[R/'src'/n for n in ['random_prepare.py','random_utils.py','random_cv.py','random_lock.py','random_evaluate.py','run_random.py','cutils.py','legacy_common.py','independent_metrics.py']]+[R/'config'/n for n in ['candidate_grid.json','execution_policy_03C.json']]
 extra={'sealed_expected':[{'path':str(p.relative_to(R)),'SHA256':sha(p),'bytes':p.stat().st_size} for p in sorted((R/'random/sealed').rglob('*')) if p.is_file()],'source_inputs_expected':[{'path':str(p.relative_to(R)),'SHA256':sha(p)} for p in sorted((R/'random/inputs').rglob('*')) if p.is_file()],'full_source_membership_SHA256':{str(p.relative_to(R)):sha(p) for p in sorted((R/'random').glob('*_membership.csv'))},'split_gates_before_any_random_fit':True}
else:raise ValueError(mode)
assert not dest.exists(),'Refuse replacing a pre-fit freeze'
atomic_json(dest,{'locked_utc':utc(),'scope':mode,'files':[{'path':str(p.relative_to(R)),'SHA256':sha(p),'bytes':p.stat().st_size} for p in sorted(paths) if p.is_file()],**extra});print(mode,'inputs/code frozen')
