"""Educational geometry and graph; no training of 3D-QSAR or GNN."""
from pathlib import Path
import json, numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors
ROOT=Path(__file__).resolve().parents[1]

def graph_features(m):
    A=Chem.GetAdjacencyMatrix(m).astype(float)
    # fixed scalar atom features and one nonlearned aggregation step
    h=np.array([a.GetAtomicNum() for a in m.GetAtoms()],dtype=float)
    return A,h,h+A@h

def main():
    m=Chem.AddHs(Chem.MolFromSmiles('CCCCO'))
    p=AllChem.ETKDGv3();p.randomSeed=42;p.numThreads=1
    ids=list(AllChem.EmbedMultipleConfs(m,numConfs=6,params=p))
    if not ids:raise RuntimeError('embedding failed')
    if not AllChem.MMFFHasAllMoleculeParams(m):raise RuntimeError('MMFF parameters unavailable')
    opt=AllChem.MMFFOptimizeMoleculeConfs(m,numThreads=1,maxIters=500)
    rows=[]
    for cid,(status,energy) in zip(ids,opt):
        conf=m.GetConformer(cid);xyz=np.asarray(conf.GetPositions());assert np.isfinite(xyz).all()
        rows.append({'conformer_id':int(cid),'MMFF_status':int(status),'MMFF_energy_kcal_mol':float(energy),'radius_of_gyration_A':float(rdMolDescriptors.CalcRadiusOfGyration(m,confId=cid))})
    converged=[a for a in rows if a['MMFF_status']==0];assert converged
    writer=Chem.SDWriter(str(ROOT/'results/ch20_conformers.sdf'))
    for cid in ids:writer.write(m,confId=cid)
    writer.close()
    g=Chem.MolFromSmiles('CCO');A,h,h1=graph_features(g)
    order=[2,0,1];g2=Chem.RenumberAtoms(g,order);A2,h2,h12=graph_features(g2)
    assert np.array_equal(h12,h1[order]);assert np.sum(h1)==np.sum(h12)
    result={'scope':'EDUCATIONAL_GEOMETRY_AND_FIXED_GRAPH_AGGREGATION_NOT_MODEL_TRAINING','rdkit':rdBase.rdkitVersion,'smiles':'CCCCO','requested_conformers':6,'actual_conformers':len(ids),'conformers':rows,'graph_smiles':'CCO','adjacency':A.astype(int).tolist(),'h':h.tolist(),'h_next':h1.tolist(),'readout_sum':float(h1.sum()),'renumbered_readout_sum':float(h12.sum()),'new_model_fits':0}
    (ROOT/'results/ch20.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
