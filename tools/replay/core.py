"""Scientific transformations, separated from networking and model execution."""
import hashlib, math
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize

def pic50(value, units='nM', relation='='):
    if units!='nM':raise ValueError('wrong_units')
    if relation!='=':raise ValueError('censored_or_missing_relation')
    try:v=float(value)
    except (ValueError,TypeError):raise ValueError('invalid_value')
    if not math.isfinite(v) or v<=0:raise ValueError('nonpositive_or_nonfinite_value')
    return 9-math.log10(v)

def structure(smiles):
    if not isinstance(smiles,str) or not smiles:raise ValueError('missing_smiles')
    m=Chem.MolFromSmiles(smiles)
    if m is None:raise ValueError('invalid_smiles')
    if len(Chem.GetMolFrags(m))!=1:raise ValueError('multicomponent_structure')
    if m.GetNumHeavyAtoms()==0:raise ValueError('no_heavy_atoms')
    return m,Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)

def aggregate(values):
    a=np.asarray(values,dtype=float)
    if len(a)==0 or not np.isfinite(a).all():raise ValueError('invalid_duplicate_values')
    if np.ptp(a)>1:raise ValueError('conflicting_duplicate_group')
    return float(np.median(a))

def group_keys(m):
    norm=rdMolStandardize.Cleanup(Chem.Mol(m))
    norm=rdMolStandardize.Uncharger().uncharge(norm)
    norm=rdMolStandardize.TautomerEnumerator().Canonicalize(norm)
    Chem.RemoveStereochemistry(norm)
    equiv=Chem.MolToSmiles(norm,canonical=True,isomericSmiles=False)
    sc=[]
    for mol in [m,norm]:
        s=MurckoScaffold.GetScaffoldForMol(mol)
        sc.append(Chem.MolToSmiles(s,canonical=True,isomericSmiles=False) if s.GetNumAtoms() else '__ACYCLIC__')
    return equiv,sorted(set(sc))

def connected_groups(keys):
    parent=list(range(len(keys)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,(equiv,scaffolds) in enumerate(keys):
        for k in [('E',equiv)]+[('S',s) for s in scaffolds]:
            if k in seen:parent[root(i)]=root(seen[k])
            else:seen[k]=i
    members={}
    for i in range(len(keys)):members.setdefault(root(i),[]).append(i)
    ids={r:'G'+hashlib.sha256('|'.join(sorted(keys[i][0] for i in ii)).encode()).hexdigest()[:16] for r,ii in members.items()}
    return [ids[root(i)] for i in range(len(keys))]

def features(mols):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    x=np.asarray([gen.GetFingerprintAsNumPy(m) for m in mols],dtype=np.uint8)
    d=np.asarray([[Descriptors.MolWt(m),Descriptors.MolLogP(m),Descriptors.TPSA(m),Lipinski.NumHDonors(m),Lipinski.NumHAcceptors(m),Lipinski.NumRotatableBonds(m)] for m in mols])
    assert x.shape==(len(mols),2048) and np.isin(x,[0,1]).all()
    assert d.shape==(len(mols),6) and np.isfinite(d).all()
    return x,d

def metrics(y,p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {'MAE':float(mean_absolute_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':float(r2_score(y,p))}
