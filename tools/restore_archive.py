"""Verify and extract a trusted historical archive to a NEW folder; never execute code."""
import argparse,zipfile,json,hashlib,stat
from pathlib import Path,PurePosixPath
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
index=json.loads((Path(__file__).resolve().parents[1]/'projects/archive_index.json').read_text());ref=next((r for r in index if r['archive']==a.archive.name),None)
if not ref: p.error('Unknown archive name')
with a.archive.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
if h!=ref['sha256'] or a.archive.stat().st_size!=ref['bytes']:p.error('Archive digest or size mismatch')
with zipfile.ZipFile(a.archive) as z:
 if z.testzip() is not None:raise ValueError('Corrupt archive')
 for info in z.infolist():
  n=PurePosixPath(info.filename)
  if n.is_absolute() or '..' in n.parts or '\\' in info.filename or stat.S_ISLNK(info.external_attr>>16):raise ValueError('Unsafe member')
 a.output.mkdir(parents=True,exist_ok=False);z.extractall(a.output)
print('Extracted verified archive. Read documentation; do not execute unreviewed code.')
