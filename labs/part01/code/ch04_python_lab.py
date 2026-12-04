"""Introductory Python, RDKit, tables and a synthetic learning exercise, not research QSAR."""
import sys, math, platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
import pandas as pd
import rdkit, sklearn, matplotlib
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from common import OUTPUT, plt, savefig, write_json

def pac50_from_um(value):
    if not math.isfinite(value) or value<=0: raise ValueError('Positive finite AC50 required')
    return 6-math.log10(value)

def reference_match():
    lock = Path(__file__).resolve().parents[1] / 'evidence' / 'requirements_reference_04A.txt'
    expected = dict(line.strip().split('==', 1) for line in lock.read_text().splitlines() if '==' in line and not line.lstrip().startswith('#'))
    observed = {}
    for name in expected:
        try: observed[name] = version(name)
        except PackageNotFoundError: observed[name] = None
    return {'python_expected':'3.12.16', 'package_versions_expected':expected, 'package_versions_observed':observed, 'matches':sys.version.split()[0]=='3.12.16' and expected==observed}

def main():
    assert pac50_from_um(1)==6 and pac50_from_um(10)==5
    for value in (0,-1,float('nan'),float('inf')):
        try: pac50_from_um(value)
        except ValueError: pass
        else: raise AssertionError('Invalid concentration accepted')
    df=pd.DataFrame({'id':['T01','T02','T03','T04','T05'],'name':['Ethanol','Dimethyl ether','Acetone','Acetic acid','Benzene'],'smiles':['CCO','COC','CC(=O)C','CC(=O)O','c1ccccc1']})
    assert df.id.is_unique
    records=[]
    for row in df.itertuples(index=False):
        m=Chem.MolFromSmiles(row.smiles)
        if m is None or not m.GetNumHeavyAtoms(): raise ValueError(row.id)
        records.append([Descriptors.MolWt(m),Descriptors.MolLogP(m),rdMolDescriptors.CalcTPSA(m),rdMolDescriptors.CalcNumHBD(m),rdMolDescriptors.CalcNumHBA(m),rdMolDescriptors.CalcNumRotatableBonds(m)])
    names=['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds']; features=pd.DataFrame(records,columns=names); assert np.isfinite(features.to_numpy()).all(); df=pd.concat([df,features],axis=1); df.to_csv(OUTPUT/'ch04_descriptors.csv',index=False)
    assert round(float(df.loc[0,'MolWt']),2)==46.07
    X_train=np.array([[0.],[1.],[2.],[3.]]); y_train=np.array([1.,3.2,4.8,7.]); X_test=np.array([[4.],[5.]]); y_test=np.array([9.,11.]); model=LinearRegression().fit(X_train,y_train); base=DummyRegressor(strategy='mean').fit(X_train,y_train)
    p=model.predict(X_test); b=base.predict(X_test); mae=float(mean_absolute_error(y_test,p)); base_mae=float(mean_absolute_error(y_test,b)); assert np.isclose(mae,.12) and np.isclose(base_mae,6)
    pd.DataFrame({'x':X_test[:,0],'synthetic_y':y_test,'linear_prediction':p,'dummy_prediction':b}).to_csv(OUTPUT/'ch04_synthetic_predictions.csv',index=False)
    write_json('ch04_lab_results.json',{'scope':'teaching only; no biological activity','ethanol_MolWt':float(df.loc[0,'MolWt']),'linear_MAE':mae,'dummy_MAE':base_mae,'synthetic_model_fit_count':2,'pAC50_examples_um':{'1':pac50_from_um(1),'10':pac50_from_um(10)}})
    write_json('environment.json',{'python':sys.version.split()[0],'platform':platform.platform(),'rdkit':rdkit.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__,'scope':'educational execution; see reference_environment_match', 'reference_environment_match':reference_match()})
    fig,ax=plt.subplots(figsize=(6,3.2)); ax.bar(df.id,df.MolWt,color='#d0d0d0',edgecolor='black',hatch='//'); ax.set(xlabel='Educational structure ID',ylabel='Calculated molecular weight (Da)'); savefig(fig,'Figure_04_01_molwt')
    print('PASS: descriptor table, conversion edge cases, synthetic fits and test MAE')
if __name__=='__main__': main()
