"""Check evidence bytes and minimum dataset/model-card consistency; not peer review."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    rows=list(csv.DictReader((ROOT/'evidence_manifest.csv').open(encoding='utf-8')))
    assert len({a['local'] for a in rows})==len(rows)
    for a in rows:
        p=(ROOT/a['local']).resolve();assert p.is_relative_to(ROOT/'evidence')
        assert p.stat().st_size==int(a['bytes']) and sha(p)==a['sha256'],a['local']
    cards=[]
    for target in ['CYP3A4','hERG']:
        e=ROOT/'evidence';d=json.loads((e/f'dataset_{target}.json').read_text());m=json.loads((e/f'model_{target}.json').read_text())
        assert d['dataset']==m['model']==target
        assert d['raw_records']==d['retained_source_rows']+d['excluded_source_rows']
        assert d['unique_structures']==m['official_split']['train']+m['official_split']['test']
        assert m['algorithm']['candidate_id']==m['fresh_replay_selection']
        assert d['rights_basis'] and m['limitations'] and d['limitations']
        cards.append({'target':target,'AID':d['AID'],'endpoint':d['endpoint'],'candidate_id':m['algorithm']['candidate_id'],'train':m['official_split']['train'],'test':m['official_split']['test'],'limitations':len(m['limitations'])})
    result={'scope':'FILE_AND_SCHEMA_CHECK_NOT_SCIENTIFIC_PEER_REVIEW','files_matched':len(rows),'cards':cards}
    (ROOT/'results/ch21.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
