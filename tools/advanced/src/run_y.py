"""Sequential bounded Y-permutation stages; atomic candidate-level resumption."""
import sys,subprocess,json,pathlib
R=pathlib.Path(__file__).resolve().parents[1];python=sys.executable
for i in range(1,21):
 for task in ['regression','classification']:
  out=R/'y'/task/f'permutation_{i:02d}';stage=f'Y_{task}_{i:02d}'
  p=subprocess.run([python,'src/stage_runner.py',stage,python,'-u','src/y_permutation.py',task,str(i)],cwd=R)
  if p.returncode:raise SystemExit(p.returncode)
print('ALL_4400_Y_FITS_VERIFIED',flush=True)
