"""Fetch the additional rejected JNK3 source needed by chapter05; exact bytes only."""
import argparse,json,urllib.request,hashlib,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[]
 for e in json.loads((ROOT/'data/lab_source_manifest.json').read_text())['files']:
  time.sleep(.6);q=a.out/e['path'];q.parent.mkdir(parents=True,exist_ok=True)
  with urllib.request.urlopen(urllib.request.Request(e['url'],headers={'User-Agent':'QSAR-R5-reproducibility'}),timeout=30) as f:b=f.read(8*1024**2+1)
  actual=hashlib.sha256(b).hexdigest();ok=len(b)==e['bytes'] and actual==e['sha256'];rows.append({**e,'observed_bytes':len(b),'observed_SHA256':actual,'pass':ok,'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat()});(a.out/'download_receipt.json').write_text(json.dumps(rows,indent=2)+'\n')
  if not ok:raise ValueError('Official JNK3 source changed; do not substitute: '+e['path'])
  q.write_bytes(b)
 print(json.dumps({'status':'PASS','files':len(rows),'live_requests':len(rows)}))
if __name__=='__main__':main()
