import pathlib,subprocess,sys,json
R=pathlib.Path(__file__).resolve().parents[1]
def run(stage,*args):
 p=subprocess.run([sys.executable,'src/stage_runner.py',stage,sys.executable,'-u',*args],cwd=R)
 if p.returncode:raise SystemExit(p.returncode)
for c in json.loads((R/'config/candidate_grid.json').read_text()):run('Random_CV_'+c['candidate_id'],'src/random_cv.py',c['candidate_id'])
run('Random_lock_refit','src/random_lock.py');run('Random_single_evaluation','src/random_evaluate.py')
