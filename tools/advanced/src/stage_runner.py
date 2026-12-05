"""Run one bounded stage and persist CPU, elapsed time, RAM and exit status."""
import datetime,json,os,pathlib,resource,subprocess,sys,time
R=pathlib.Path(__file__).resolve().parents[1]
name=sys.argv[1];args=sys.argv[2:]
def limits():
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(1800,1800))
start=time.monotonic();before=resource.getrusage(resource.RUSAGE_CHILDREN)
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='2',MPLBACKEND='Agg')
with (R/'logs'/f'{name}.log').open('w') as f:
    f.write('$ '+' '.join(args)+'\n');f.flush()
    p=subprocess.Popen(args,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=limits)
    try:code=p.wait(timeout=1800)
    except subprocess.TimeoutExpired:
        p.kill();p.wait();code=124;f.write('\nSTAGE_TIMEOUT_1800_SECONDS\n')
after=resource.getrusage(resource.RUSAGE_CHILDREN)
row=dict(stage=name,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),argv=args,exit_code=code,wall_seconds=time.monotonic()-start,user_cpu_seconds=after.ru_utime-before.ru_utime,system_cpu_seconds=after.ru_stime-before.ru_stime,max_rss_kib=after.ru_maxrss,ram_limit_bytes=4*1024**3,threads_cap=2)
with (R/'logs/resources.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
with (R/'logs/commands.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
print(json.dumps(row),flush=True);sys.exit(code)
