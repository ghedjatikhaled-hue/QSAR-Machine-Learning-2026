"""Recover the locked PubChem snapshot, including partial CSV responses.
MIT original code. No research fitting, no changed-data acceptance.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/source_snapshot_manifest.json'
MAX_BYTES = 8 * 1024 * 1024

def digest(b):
    return hashlib.sha256(b).hexdigest()

def validate(entry):
    path, url = entry['path'], entry['url']
    m = re.fullmatch(r'raw/AID(1645841|588834)/batch[0-9]{3}\.csv', path)
    u = urlsplit(url)
    if not m or u.scheme != 'https' or u.netloc != 'pubchem.ncbi.nlm.nih.gov' or u.path != f'/rest/pug/assay/aid/{m[1]}/CSV' or not re.fullmatch(r'sid=[0-9]+(?:,[0-9]+)*', u.query):
        raise ValueError('Unexpected manifest path or URL')
    sids = u.query[4:].split(',')
    if len(set(sids)) != len(sids):
        raise ValueError('Duplicate requested SID')
    if not 0 < entry['bytes'] <= MAX_BYTES or not re.fullmatch(r'[a-f0-9]{64}',entry['sha256']):
        raise ValueError('Invalid expected size/digest')
    return u._replace(query='').geturl(), sids

def parse_records(b):
    # Keep original physical lines/quoting; csv.reader.line_num handles multiline records.
    if len(b) > MAX_BYTES:
        raise ValueError('Response exceeds safety limit')
    s = b.decode('utf-8')
    lines = io.StringIO(s, newline='').readlines()
    reader = csv.reader(lines, strict=True)
    metadata, rows = [], {}
    end = 0
    for i, row in enumerate(reader):
        raw = ''.join(lines[end:reader.line_num]).encode('utf-8')
        end = reader.line_num
        if i == 0:
            if row[:2] != ['PUBCHEM_RESULT_TAG','PUBCHEM_SID']:
                raise ValueError('Not a PubChem activity CSV')
            width = len(row)
            metadata.append(raw)
            continue
        if len(row) != width:
            raise ValueError('Wrong number of CSV fields')
        if not row[1].isdigit():
            if rows or row[0] not in {'RESULT_TYPE','RESULT_DESCR','RESULT_UNIT','RESULT_IS_ACTIVE_CONCENTRATION','RESULT_ATTR_CONC_MICROMOL'}:
                raise ValueError('Unexpected metadata row')
            metadata.append(raw)
        else:
            if not row[0].isdigit():
                raise ValueError('Non-numeric result tag')
            if row[1] in rows:
                raise ValueError('Duplicate SID in response')
            rows[row[1]] = (int(row[0]),raw)
    if not metadata:
        raise ValueError('Empty response')
    return b''.join(metadata), rows

def recover(entry, parts, request=None):
    base, sids = validate(entry)
    wanted = set(sids)
    header = None
    records = {}
    def add(blob, expected):
        nonlocal header
        h, data = parse_records(blob)
        if header is None: header = h
        elif h != header: raise ValueError('Metadata bytes changed between responses')
        if set(data) - set(expected): raise ValueError('Unrequested SID')
        for sid, item in data.items():
            if sid in records and records[sid] != item:
                raise ValueError('Conflicting response for SID '+sid)
            records[sid] = item
    for b in parts:
        add(b,wanted)
    if not parts and request is not None:
        first = request(entry['url'])
        if len(first)==entry['bytes'] and digest(first)==entry['sha256']:
            return first, {'recovered_missing':0,'missing':[],'mode':'exact_response'}
        add(first,wanted)
    missing = [s for s in sids if s not in records]
    initial_missing = len(missing)
    if request is not None and missing:
        # Only ask for missing SIDs. Retry in smaller groups, then singles.
        for size in (40, 10, 1):
            todo = [s for s in sids if s not in records]
            for i in range(0,len(todo),size):
                q = todo[i:i+size]
                add(request(base+'?sid='+','.join(q)),q)
            if wanted==set(records): break
    missing = [s for s in sids if s not in records]
    if missing: raise ValueError(f'{len(missing)} requested SIDs still missing')
    tags = [tag for tag,raw in records.values()]
    if len(set(tags))!=len(tags): raise ValueError('Duplicate result tag')
    b = header+b''.join(raw for tag,raw in sorted(records.values(),key=lambda x:x[0]))
    if len(b)!=entry['bytes'] or digest(b)!=entry['sha256']:
        raise ValueError('Recovered data differ from locked snapshot; do not substitute')
    return b, {'recovered_missing':initial_missing,'missing':[],'mode':'reconstructed_exact_bytes'}

class Network:
    def __init__(self, limit=300):
        self.calls=0; self.limit=limit
    def __call__(self,url):
        for attempt in range(3):
            if self.calls>=self.limit: raise RuntimeError('Request budget exceeded')
            self.calls+=1
            time.sleep(0.5) # <= 2 sequential requests/s before latency, below PubChem limit
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'QSAR-Book educational research snapshot recovery'})
                with urllib.request.urlopen(req,timeout=30) as response:
                    if response.status!=200 or response.geturl()!=url:
                        raise ValueError('Unexpected response/redirect')
                    b=response.read(MAX_BYTES+1)
                if len(b)>MAX_BYTES: raise ValueError('Response too large')
                return b
            except urllib.error.HTTPError as exc:
                if exc.code not in {429,500,502,503,504} or attempt==2 or self.calls>=self.limit: raise
                time.sleep(max(2**attempt, min(60,int(exc.headers.get('Retry-After','0'))) if exc.headers.get('Retry-After','').isdigit() else 0))
            except (urllib.error.URLError,TimeoutError):
                if attempt==2 or self.calls>=self.limit: raise
                time.sleep(2**attempt)

def destination(root,path):
    p=root/path
    for q in (p,*p.parents):
        if q.is_symlink(): raise ValueError('Refusing symlink destination')
        if q==root: break
    return p

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--verify',action='store_true');mode.add_argument('--download',action='store_true');mode.add_argument('--import-csv',nargs='+',type=Path)
    p.add_argument('--batch',help='Exact relative batch path for manual import/test');p.add_argument('--limit',type=int);p.add_argument('--report',type=Path);p.add_argument('--max-requests',type=int,default=300)
    a=p.parse_args();all_entries=json.loads(MANIFEST.read_text())['files'];entries=all_entries
    if a.batch: entries=[e for e in entries if e['path']==a.batch]
    if a.limit is not None:
        if not 1<=a.limit<=len(entries):p.error('Invalid limit')
        entries=entries[:a.limit]
    if not entries or (a.import_csv and len(entries)!=1):p.error('Manual import requires exactly one --batch')
    if not 1<=a.max_requests<=300:p.error('max-requests must be 1..300')
    network=Network(a.max_requests); results=[]
    root=a.out.absolute()
    for e in entries:
        try:
            validate(e);dest=destination(root,e['path'])
            if dest.exists():
                b=dest.read_bytes();detail={'mode':'verified_existing'}
            elif a.verify:raise FileNotFoundError(e['path'])
            else:
                parts=[x.read_bytes() for x in a.import_csv] if a.import_csv else []
                b,detail=recover(e,parts,network if a.download else None)
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as f:f.write(b)
            if len(b)!=e['bytes'] or digest(b)!=e['sha256']:raise ValueError('Existing file does not match; preserve it, use another directory')
            result={'path':e['path'],'status':'PASS',**detail}
        except Exception as exc:
            result={'path':e['path'],'status':'FAIL','error':str(exc)}
        results.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
        if result['status']=='FAIL' and not a.verify:break
    summary={'scope':'LOCKED_SOURCE_BYTES_ONLY','verified':sum(x['status']=='PASS' for x in results),'planned':len(entries),'live_requests':network.calls,'full_snapshot':len(entries)==len(all_entries) and len(results)==len(entries) and all(x['status']=='PASS' for x in results),'results':results}
    print(json.dumps(summary,ensure_ascii=False))
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        with a.report.open('x') as f:json.dump(summary,f,indent=2)
    return 0 if len(results)==len(entries) and all(x['status']=='PASS' for x in results) else 1

if __name__=='__main__':raise SystemExit(main())
