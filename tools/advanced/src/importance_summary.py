import json,importlib.util
import numpy as np,pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from cutils import *
result={'status':'COMPLETED','diagnostic_fold_fits':10,'primary_final_refits':0,'primary_holdout_predictions':0,'repeats':5,'seed':42,'method':'Exact installed sklearn per-feature kernel, same random_seed as permutation_importance(random_state42);128-feature chunks preserve all features/repeats','scoring':'MAE increase for regression / AP decrease for classification','aggregation':'unweighted means of fold means; SD ddof0 across5folds','limitations':['Correlated features can share or conceal importance. Negative and zero values retained.','Morgan bits may alias multiple atom environments; examples are noncausal and not unique structural assignments.','CYP conditional inhibitory-curve potency; hERG variable-dose functional source outcomes with construct/campaign limitations.'],'SHAP':{'status':'NOT_RUN_PACKAGE_UNAVAILABLE','installed':importlib.util.find_spec('shap') is not None,'reason':'SHAP is absent in original frozen environment. Optional diagnostic; no package installation or version change to perform it.'},'tasks':{}}
for task,nfeatures in [('regression',2048),('classification',6)]:
 allimp=[];checks=[]
 for fold in range(5):
  out=R/'interpretation'/task/f'fold_{fold}';j=json.loads((out/'fold_fit_checkpoint.json').read_text());assert j['OOF_max_abs_difference']<=1e-8;checks.append(j['OOF_max_abs_difference']);chunks=[np.load(out/f'chunk_{k:02d}.npz',allow_pickle=False) for k in range((nfeatures+127)//128)];assert np.array_equal(np.concatenate([c['feature_indices'] for c in chunks]),np.arange(nfeatures));a=np.concatenate([c['importance'] for c in chunks]);assert a.shape==(nfeatures,5);allimp.append(a)
 a=np.stack(allimp);means=a.mean(2);data=load_training(task);names=data['descriptor_names'] if task=='classification' else [f'Morgan_bit_{i}' for i in range(nfeatures)];table=pd.DataFrame({'feature_index':np.arange(nfeatures),'feature':names,'mean_importance':means.mean(0),'SD_across_fold_means_ddof0':means.std(0),**{f'fold_{i}_mean':means[i] for i in range(5)}});table=table.sort_values(['mean_importance','feature_index'],ascending=[False,True]);table.to_csv(R/'interpretation'/f'{task}_importance.csv',index=False,float_format='%.17g');np.savez_compressed(R/'interpretation'/f'{task}_all_importances.npz',importance=a);result['tasks'][task]={'features':nfeatures,'folds':5,'repeats':5,'raw_scores':nfeatures*5*5,'negative_mean_features':int((means.mean(0)<0).sum()),'zero_mean_features':int((means.mean(0)==0).sum()),'positive_mean_features':int((means.mean(0)>0).sum()),'OOF_baseline_max_abs_differences':checks,'top20_or_all':table.head(20).to_dict(orient='records')}
 if task=='regression':
  compounds=read_csv(R/'interpretation/reference/CYP3A4_train_compounds.csv').set_index('compound_id');assert set(compounds.index)==set(data['ids']);gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True);examples=[]
  for bit in table.head(20).feature_index:
   candidates=sorted(data['ids'][data['X'][:,int(bit)]==1])[:3]
   for cid in candidates:
    smiles=compounds.loc[cid,'canonical_smiles'];mol=Chem.MolFromSmiles(smiles);ao=rdFingerprintGenerator.AdditionalOutput();ao.CollectBitInfoMap();fp=gen.GetFingerprint(mol,additionalOutput=ao);assert fp[int(bit)]==1
    for atom,radius in ao.GetBitInfoMap()[int(bit)]:
     bonds=list(Chem.FindAtomEnvironmentOfRadiusN(mol,radius,atom));atoms={atom}
     for b in bonds:bond=mol.GetBondWithIdx(b);atoms.update([bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()])
     fragment=Chem.MolFragmentToSmiles(mol,atomsToUse=sorted(atoms),bondsToUse=bonds,isomericSmiles=True,canonical=True);examples.append({'bit':int(bit),'compound_id':cid,'canonical_smiles':smiles,'center_atom':atom,'radius':radius,'environment_fragment_smiles':fragment,'scope':'training_only','unique_or_causal_assignment':False})
  pd.DataFrame(examples).to_csv(R/'interpretation/Morgan_top_bit_examples.csv',index=False);result['Morgan_environment_examples']={'top_bits':20,'max_compounds_per_bit':3,'rows':len(examples),'selection':'lexicographic training compound IDs carrying each bit; all bitInfo entries within selected compounds','file':'interpretation/Morgan_top_bit_examples.csv'}
assert result['SHAP']['installed'] is False,'SHAP availability changed; inspect optional scope before claiming unavailable'
atomic_json(R/'03C_Interpretation_Summary.json',result);print(json.dumps({'status':'COMPLETED','tasks':{k:{q:w for q,w in v.items() if q!='top20_or_all'} for k,v in result['tasks'].items()},'SHAP':result['SHAP']}))
