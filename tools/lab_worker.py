"""Execute a lab with logged small synthetic fits; forbid models/network and outside writes."""
from pathlib import Path
import sys,os,runpy,json,hashlib,datetime,stat
import numpy as np
from sklearn.dummy import DummyRegressor,DummyClassifier
from sklearn.linear_model import LinearRegression,Ridge,Lasso,LogisticRegression
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,GradientBoostingRegressor
from sklearn.svm import SVR,SVC
from sklearn.cross_decomposition import PLSRegression
fit_depth=0
script=Path(sys.argv[1]).resolve();allowed=script.parents[1];fitlog=[];denied=[];discard_sink=[];tag=script.stem+('_chapter_'+sys.argv[sys.argv.index('--chapter')+1] if '--chapter' in sys.argv else '');dest=allowed/'results'/('guard_'+tag+'.json');dest.parent.mkdir(exist_ok=True)
def hook(event,args):
 if event=='socket.connect':denied.append('network');raise PermissionError('Book labs do not access network')
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];write=(isinstance(mode,str) and any(x in mode for x in ['w','a','x','+'])) or (mode is None and bool(flags&3))
 if p.suffix in ['.joblib','.pkl','.pickle']:denied.append(str(p));raise PermissionError('No model deserialization in labs')
 if write and p==Path('/dev/null'):
  device=p.stat();assert stat.S_ISCHR(device.st_mode) and (os.major(device.st_rdev),os.minor(device.st_rdev))==(1,3),'Unexpected discard device'
  discard_sink.append('/dev/null');return
 if write and not p.is_relative_to(allowed):denied.append(str(p));raise PermissionError('Lab write outside fresh workspace')
sys.addaudithook(hook)
for cls in [DummyRegressor,DummyClassifier,LinearRegression,Ridge,Lasso,LogisticRegression,RandomForestRegressor,RandomForestClassifier,GradientBoostingRegressor,SVR,SVC,PLSRegression]:
 old=cls.fit
 def wrapped(self,X,y,*args,_old=old,_cls=cls,**kwargs):
  global fit_depth
  if len(X)>200:raise PermissionError('Research-sized estimator fit forbidden in teaching labs')
  j={'estimator':_cls.__name__,'rows':len(X),'shape':list(np.shape(X)),'y_SHA256':hashlib.sha256(np.asarray(y).tobytes()).hexdigest(),'scope':'small synthetic teaching fixture; source reviewed','UTC':datetime.datetime.now(datetime.timezone.utc).isoformat()};j['nested_depth']=fit_depth;j['top_level']=fit_depth==0;fit_depth+=1
  try:value=_old(self,X,y,*args,**kwargs)
  finally:fit_depth-=1
  fitlog.append(j);return value
 cls.fit=wrapped
status='FAIL';error=None
try:
 sys.path.insert(0,str(script.parent));sys.argv=sys.argv[1:]
 try:runpy.run_path(str(script),run_name='__main__')
 except SystemExit as exc:
  if exc.code not in [None,0]:raise
 status='PASS'
except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
finally:dest.write_text(json.dumps({'status':status,'script':script.name,'script_SHA256':hashlib.sha256(script.read_bytes()).hexdigest(),'synthetic_fits':fitlog,'new_research_fits':0,'previous_models_loaded':False,'denied_events':denied,'verified_discard_device_writes':discard_sink,'error':error},indent=2)+'\n')
