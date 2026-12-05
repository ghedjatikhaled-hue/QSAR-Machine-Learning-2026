"""Run book labs in a new workspace, without network or research fitting."""
import argparse,os,sys,subprocess,shutil,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=argparse.ArgumentParser();P.add_argument('--chapters',nargs='+',type=int);P.add_argument('--all',action='store_true');P.add_argument('--archive04a',type=Path);P.add_argument('--support',type=Path);P.add_argument('--out',type=Path,required=True);a=P.parse_args()
nums=list(range(1,23)) if a.all else sorted(set(a.chapters or []))
if not nums or any(n<1 or n>22 for n in nums): P.error('choose chapters 1..22 or --all')
if any(n not in (2,4,20) for n in nums) and (a.support is None or not a.support.is_dir()): P.error('Historical labs require authorized extracted private_support; see REPRODUCE.md')
generated=False
if a.support is not None and (a.support/'source_support_receipt.json').is_file():
 receipt=json.loads((a.support/'source_support_receipt.json').read_text());assert receipt['status']=='GENERATED_FROM_VERIFIED_SOURCE_REPLAY'
 if a.all:assert receipt['complete_advanced_evidence'],'Full advanced evidence not complete'
 for item in receipt['files']:
  f=(a.support/item['path']).resolve();assert f.is_relative_to(a.support.resolve()) and hashlib.sha256(f.read_bytes()).hexdigest()==item['SHA256']
 generated=True
if 1 in nums and not generated:
 if a.archive04a is None or not a.archive04a.is_file(): P.error('Chapter1 needs verified source-support or original04A ZIP')
 with a.archive04a.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!='fc7708460e853bb29097c9b63a9b4c73c7fdd5643428f07cf4f5dd04b687a2cc':P.error('04A SHA mismatch')
out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
env={**os.environ,'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'}
results=[]; copied=set()
for n in nums:
 part=f'part{1 if n<=4 else 2 if n<=10 else 3 if n<=18 else 4:02d}';dest=out/part
 if part not in copied:
  shutil.copytree(ROOT/'labs'/part,dest)
  if a.support is not None: shutil.copytree(a.support/'labs'/part,dest,dirs_exist_ok=True)
  if part=='part01' and a.support is None:
   (dest/'evidence').mkdir(exist_ok=True)
   shutil.copyfile(ROOT/'environment/requirements-reference-04A.txt',dest/'evidence/requirements_reference_04A.txt')
  for p in ['outputs','results','figures']: (dest/p).mkdir(exist_ok=True)
  copied.add(part)
 names={1:'ch01_evidence.py',2:'ch02_structures.py',3:'ch03_statistics.py',4:'ch04_python_lab.py'}
 name=names[n] if n<=4 else 'labs_05B.py' if n<=10 else f'ch{n}.py'
 cmd=[sys.executable,str(ROOT/'tools/lab_worker.py'),str(dest/'code'/name)] if generated else [sys.executable,str(dest/'code'/name)]
 env['MPLCONFIGDIR']=str(dest/'cache/matplotlib')
 (dest/'cache/matplotlib').mkdir(parents=True,exist_ok=True)
 if n==1:cmd+=['--source-evidence',str(dest/'evidence/source_main')] if generated else ['--archive',str(a.archive04a.resolve())]
 if 5<=n<=10:cmd+=['--chapter',str(n)]
 try:
  p=subprocess.run(cmd,cwd=dest,env=env,capture_output=True,text=True,timeout=180)
  (out/f'ch{n:02d}.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8');status='PASS' if p.returncode==0 else 'FAIL';rc=p.returncode
 except subprocess.TimeoutExpired as e:
  (out/f'ch{n:02d}.log').write_text(str(e),encoding='utf-8');status='TIMEOUT';rc=None
 results.append({'chapter':n,'status':status,'returncode':rc});print(n,status,flush=True)
 (out/'run_results.json').write_text(json.dumps(results,indent=2))
 if generated and status!='PASS':break # fail closed; keep untouched logs and retry a new clean workspace after correction
sys.exit(0 if all(x['status']=='PASS' for x in results) else 1)
