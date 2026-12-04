"""Educational structures only; no activity values."""
import csv
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from common import OUTPUT, FIGURES

def checked_mol(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms()==0:
        raise ValueError('Invalid or empty structure')
    return mol

def pair_figure(smiles, legends, name):
    mols=[checked_mol(s) for s in smiles]
    for m in mols: rdDepictor.Compute2DCoords(m)
    d=rdMolDraw2D.MolDraw2DSVG(900,340,450,340)
    opts=d.drawOptions(); opts.useBWAtomPalette(); opts.legendFontSize=22
    d.DrawMolecules(mols,legends=legends); d.FinishDrawing()
    text=d.GetDrawingText(); (FIGURES/f'{name}.svg').write_text(text,encoding='utf-8')
    # 6-inch print width at 300 dpi; pixel dimensions not a substitute for final size review.
    from PIL import Image
    import io
    dc=rdMolDraw2D.MolDraw2DCairo(1800,680,900,680)
    dc.drawOptions().useBWAtomPalette(); dc.drawOptions().legendFontSize=44
    dc.DrawMolecules(mols,legends=legends); dc.FinishDrawing()
    raw=Image.open(io.BytesIO(dc.GetDrawingText())).convert('RGBA')
    im=Image.new('RGBA',raw.size,'white'); im.alpha_composite(raw)
    im.convert('RGB').save(FIGURES/f'{name}.png',dpi=(300,300))

def main():
    examples={'ethanol':'CCO','ether':'COC','acetone':'CC(=O)C','cyclohexane':'C1CCCCC1','benzene':'c1ccccc1','ammonium':'[NH4+]','sodium_acetate':'CC(=O)[O-].[Na+]','chloroethane':'CCCl','lactic_1':'C[C@H](O)C(=O)O','lactic_2':'C[C@@H](O)C(=O)O','cis_trans_1':'F/C=C/F','cis_trans_2':r'F/C=C\F','acetate':'CC(=O)[O-]','acetic_acid':'CC(=O)O'}
    rows=[]; mols=[]
    for ident,s in examples.items():
        m=checked_mol(s); m.SetProp('_Name',ident); mols.append(m)
        rows.append({'id':ident,'input_smiles':s,'canonical_isomeric_smiles':Chem.MolToSmiles(m,isomericSmiles=True),'formula':rdMolDescriptors.CalcMolFormula(m),'inchi':Chem.MolToInchi(m),'inchikey':Chem.MolToInchiKey(m),'heavy_atoms':m.GetNumHeavyAtoms(),'components':len(Chem.GetMolFrags(m)),'formal_charge':Chem.GetFormalCharge(m)})
    with (OUTPUT/'ch02_structures.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    assert Chem.MolToSmiles(checked_mol('OCC'))=='CCO'
    assert checked_mol('OCC').GetNumHeavyAtoms()==3
    assert rows[0]['formula']==rows[1]['formula'] and rows[0]['canonical_isomeric_smiles']!=rows[1]['canonical_isomeric_smiles']
    a,b=map(checked_mol,[examples['lactic_1'],examples['lactic_2']]); assert Chem.MolToSmiles(a,True)!=Chem.MolToSmiles(b,True); assert Chem.MolToSmiles(a,isomericSmiles=False)==Chem.MolToSmiles(b,isomericSmiles=False)
    assert len(Chem.GetMolFrags(checked_mol(examples['sodium_acetate'])))==2
    for s in ('C1CC',''):
        try: checked_mol(s)
        except ValueError: pass
        else: raise AssertionError('Bad structure accepted')
    p=OUTPUT/'ch02_examples.sdf'; writer=Chem.SDWriter(str(p))
    for m in mols: rdDepictor.Compute2DCoords(m); writer.write(m)
    writer.close()
    recovered=list(Chem.SDMolSupplier(str(p)))
    assert len(recovered)==len(mols) and all(m is not None for m in recovered)
    assert all(Chem.MolToSmiles(a,True)==Chem.MolToSmiles(b,True) for a,b in zip(mols,recovered))
    pair_figure(['CCO','COC'],['Ethanol','Dimethyl ether'],'Figure_02_01_isomers')
    pair_figure([examples['lactic_1'],examples['lactic_2']],['Lactic acid, form 1','Lactic acid, form 2'],'Figure_02_02_stereo')
    print('PASS: 14 structures; valid/invalid parsing, equivalence, stereo, components, SDF round trip')
if __name__=='__main__': main()
