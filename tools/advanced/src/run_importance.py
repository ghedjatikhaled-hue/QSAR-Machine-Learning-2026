import subprocess,sys,pathlib
R=pathlib.Path(__file__).resolve().parents[1]
for task,features in [('regression',2048),('classification',6)]:
 for fold in range(5):
  for args in [['fit']]+[['chunk',str(k)] for k in range((features+127)//128)]:
   name='PI_'+task+'_'+str(fold)+'_'+'_'.join(args)
   p=subprocess.run([sys.executable,'src/stage_runner.py',name,sys.executable,'-u','src/importance.py',task,str(fold),*args],cwd=R)
   if p.returncode:raise SystemExit(p.returncode)
print('TEN_DIAGNOSTIC_FITS_ALL_FEATURES_COMPLETE',flush=True)
