"""Verify the 54 original PubChem activity CSVs or request them from their depositor.
No training. A changed source response is never accepted as the locked snapshot.
"""
import argparse, hashlib, json, re, time, urllib.request
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'data/source_snapshot_manifest.json').read_text(encoding='utf-8'))['files']
p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); modes=p.add_mutually_exclusive_group(required=True); modes.add_argument('--verify',action='store_true'); modes.add_argument('--download',action='store_true'); p.add_argument('--limit',type=int,default=None,help='Optional first N files for a test; not a full snapshot'); a=p.parse_args()
if a.limit is not None and not 1<=a.limit<=len(manifest): p.error('invalid limit')
if a.download: a.out.mkdir(parents=True,exist_ok=True)
failures=[]; good=0; retrieved=0
for r in manifest[:a.limit]:
    path=r['path']; url=r['url']; u=urlsplit(url)
    if not re.fullmatch(r'raw/AID(?:1645841|588834)/batch[0-9]{3}\.csv',path): raise ValueError('invalid path')
    if u.scheme!='https' or u.netloc!='pubchem.ncbi.nlm.nih.gov' or not re.fullmatch(r'/rest/pug/assay/aid/(1645841|588834)/CSV',u.path) or not re.fullmatch(r'sid=[0-9]+(?:,[0-9]+)*',u.query): raise ValueError('invalid source URL')
    dest=a.out/path
    try:
        if dest.is_symlink(): raise ValueError('refusing symlink')
        if dest.exists():
            b=dest.read_bytes()
        elif a.verify:
            raise FileNotFoundError(path)
        else:
            # Bound time/bytes, preserve the exact original destination only if it matches.
            req=urllib.request.Request(url,headers={'User-Agent':'QSAR-Book source verification; educational research'})
            with urllib.request.urlopen(req,timeout=25) as resp:
                if resp.status!=200 or urlsplit(resp.geturl()).netloc!='pubchem.ncbi.nlm.nih.gov': raise ValueError('unexpected response')
                b=resp.read(r['bytes']+1)
            if len(b)!=r['bytes'] or hashlib.sha256(b).hexdigest()!=r['sha256']: raise ValueError('live source changed; not the historical snapshot')
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f: f.write(b)
            retrieved+=1; time.sleep(.4)
        if len(b)!=r['bytes'] or hashlib.sha256(b).hexdigest()!=r['sha256']: raise ValueError('digest or byte count mismatch')
        good+=1; print('PASS',path,flush=True)
    except Exception as exc:
        failures.append({'path':path,'error':str(exc)}); print('FAIL',path,str(exc),flush=True)
        if a.download: break  # do not retry indefinitely or continue a mismatched snapshot
print(json.dumps({'scope':'SOURCE_BYTES_ONLY_NOT_MODEL_REPRODUCTION','verified':good,'planned':len(manifest[:a.limit]),'new_downloads':retrieved,'full_snapshot':a.limit is None and good==len(manifest),'failures':failures},ensure_ascii=False))
raise SystemExit(1 if failures else 0)
