"""Test partial response recovery with user-owned locked source fixtures (offline)."""
import argparse,json
from pathlib import Path
from urllib.parse import urlsplit
from fetch_snapshot import MANIFEST,parse_records,recover,validate,digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    entries=json.loads(MANIFEST.read_text())['files'];checks=[]
    def check(name,ok):
        checks.append({'test':name,'status':'PASS' if ok else 'FAIL'})
        if not ok:raise AssertionError(name)
    for e in entries:
        b=(a.fixture/e['path']).read_bytes();base,sids=validate(e);header,rows=parse_records(b)
        check(e['path']+'/fixture',digest(b)==e['sha256'] and set(rows)==set(sids))
        missing=set(sids[:2]);calls=[]
        def emit(sel):return header+b''.join(r for tag,r in sorted((rows[x] for x in sel),key=lambda x:x[0]))
        def mock(url):
            sel=urlsplit(url).query[4:].split(',');calls.append(sel)
            return emit([s for s in sel if s not in missing] if len(calls)==1 else sel)
        reconstructed,info=recover(e,[],mock)
        check(e['path']+'/partial_recovery',reconstructed==b and info['recovered_missing']==len(missing) and set(calls[1])==missing)
    e=entries[0];b=(a.fixture/e['path']).read_bytes();h,rows=parse_records(b);sids=list(rows)
    for label,parts in [('missing',[h+rows[sids[0]][1]]),('duplicate_sid',[b+rows[sids[0]][1]]),('wrong_digest',[b.replace(b'Inactive',b'Altered!',1)]),('html',[b'<html>error</html>'])]:
        try:recover(e,parts,None);ok=False
        except ValueError:ok=True
        check(label,ok)
    a.report.write_text(json.dumps({'scope':'offline_simulated_partial_responses','checks':checks,'pass':len(checks)},indent=2));print('PASS',len(checks))
if __name__=='__main__':main()
