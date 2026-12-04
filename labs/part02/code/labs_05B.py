"""Chapter 5–10 labs. Archived TRAIN data only; synthetic examples explicitly separated.
No network, no test labels, no research estimator fit, no changes to frozen artifacts.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, platform, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
import io
from rdkit.ML.Cluster import Butina
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from importlib.metadata import version, PackageNotFoundError
ROOT=Path(__file__).resolve().parents[1]; IN=ROOT/'inputs'; OUT=ROOT/'outputs'; FIG=ROOT/'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none'})

def dump(name, v):
    (OUT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def j(path): return json.loads((IN/path).read_text())
def save(fig,name):
    for ext in ('png','svg'): fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def verify_inputs():
    rows=list(csv.DictReader((ROOT/'evidence/input_manifest.csv').open()))
    for r in rows: assert hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256'],r['path']
    return len(rows)
def load_training(d):
    base=IN/'03A/data'/d
    a=pd.read_csv(base/'train_descriptors.csv',float_precision='round_trip'); b=pd.read_csv(base/'train_labels.csv',float_precision='round_trip'); c=pd.read_csv(base/'train_compounds.csv');
    assert all(x.compound_id.is_unique for x in (a,b,c)); assert set(a.compound_id)==set(b.compound_id)==set(c.compound_id)
    data=a.merge(b,on='compound_id',validate='one_to_one').merge(c,on='compound_id',validate='one_to_one')
    return data

def ch05():
    rules=j('02A/config/source_rules.json')['candidates']; out={}
    for aid in ('1284','1645841','588834'):
        q=j(f'02A/audit/AID{aid}/summary.json'); r=rules[aid]; assert q['raw_records']==r['frame_count']==r['selected_count']; assert q['mass_balance'];
        out[aid]={'version':r['aid_version'],'revision':r['revision'],'source':r['source'],'endpoint':r['endpoint'],'raw':q['raw_records'],'retained':q['retained_source_rows'],'unique':q['unique_structures'],'accepted':q['numeric_acceptance']}
    dump('ch05_sources.json',out)
    fig,ax=plt.subplots(figsize=(6,3.3)); labels=list(out); x=np.arange(3);ax.bar(x-.2,[out[k]['raw'] for k in labels],.4,label='Raw records',color='white',edgecolor='black',hatch='///');ax.bar(x+.2,[out[k]['unique'] for k in labels],.4,label='Unique structures',color='.35',edgecolor='black');ax.set_xticks(x,labels);ax.set(xlabel='PubChem AID',ylabel='Count',ylim=(0,6900));ax.legend(frameon=False,loc='upper left');save(fig,'Figure_05_01_sources')
    return out

def p_activity(value,unit,relation='='):
    if relation!='=': raise ValueError('Censored value is not an exact observation')
    factors={'M':1.,'mM':1e-3,'uM':1e-6,'nM':1e-9,'pM':1e-12}
    if unit not in factors or not math.isfinite(value) or value<=0: raise ValueError('Invalid value or unit')
    # difference of logs avoids intermediate underflow for finite tiny numbers
    return -math.log10(value)-math.log10(factors[unit])
def ch06():
    ex=[(1,'uM'),(10,'uM'),(100,'nM'),(0.1,'uM'),(1,'nM')]; rows=[{'value':v,'unit':u,'p':p_activity(v,u)} for v,u in ex];assert [r['p'] for r in rows]==[6.,5.,7.,7.,9.]
    invalid=[(0,'nM','='),(-1,'nM','='),(float('nan'),'nM','='),(float('inf'),'nM','='),(10,'mg/L','='),(10,'nM','>'),(10,'nM','<')]
    for a in invalid:
        try: p_activity(*a)
        except ValueError: pass
        else: raise AssertionError(a)
    dump('ch06_units.json',{'scope':'synthetic concentration examples','converted':rows,'invalid_rejected':len(invalid)})
    x=np.logspace(-3,3,301);fig,ax=plt.subplots(figsize=(5.8,3.3));ax.semilogx(x,6-np.log10(x),color='black');ax.scatter([.1,1,10],[7,6,5],color='black');ax.set(xlabel='Concentration (uM)',ylabel='Negative log10 of molar concentration');ax.grid(alpha=.18);save(fig,'Figure_06_01_log_activity')

def curate_toy(rows):
    groups={}; rejected=[]
    for rid,s,v,u,rel in rows:
        m=Chem.MolFromSmiles(s)
        if m is None or m.GetNumHeavyAtoms()==0 or len(Chem.GetMolFrags(m))!=1: rejected.append((rid,'structure'));continue
        try: p=p_activity(v,u,rel)
        except ValueError: rejected.append((rid,'measurement'));continue
        key=Chem.MolToSmiles(m,isomericSmiles=True);groups.setdefault(key,[]).append((rid,p))
    accepted=[]
    for key,values in sorted(groups.items()):
        ps=[v for _,v in values]
        if max(ps)-min(ps)>1: rejected.extend((r,'conflict') for r,_ in values)
        else: accepted.append({'canonical_smiles':key,'source_ids':[r for r,_ in values],'median_p':float(np.median(ps))})
    assert sum(len(v['source_ids']) for v in accepted)+len(rejected)==len(rows)
    return accepted,rejected

def ch07():
    rows=[('T1','CCO',100,'nM','='),('T2','OCC',200,'nM','='),('T3','CCN',1,'nM','='),('T4','NCC',1000,'nM','='),('T5','CC.[Na+]',1,'uM','='),('T6','CCC',1,'uM','>'),('T7','not_smiles',1,'uM','='),('T8','CC(=O)O',1,'uM','=')]
    a,r=curate_toy(rows); assert len(a)==2 and len(r)==5
    stats={}
    for aid in ('1645841','588834'):
        s=j(f'02A/audit/AID{aid}/summary.json'); assert s['raw_records']==s['retained_source_rows']+s['excluded_source_rows'];assert sum(s['exclusion_reasons'].values())==s['excluded_source_rows'];stats[aid]={k:s[k] for k in ['raw_records','retained_source_rows','excluded_source_rows','retained_measurements','unique_structures','exclusion_reasons']}
    dump('ch07_curation.json',{'synthetic_accepted':a,'synthetic_rejected':r,'archived_audits':stats})
    fig,axs=plt.subplots(1,2,figsize=(8,3.8),sharey=False,layout='constrained')
    for ax,aid in zip(axs,stats):
        s=stats[aid];ax.bar(['Raw','Accepted\nrows','Unique'],[s['raw_records'],s['retained_source_rows'],s['unique_structures']],color=['white','.65','.3'],edgecolor='black');ax.set_title('AID '+aid);ax.set_ylabel('Count')
    save(fig,'Figure_07_01_curation')

NAMES=['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds']
def descriptors(m): return [Descriptors.MolWt(m),Descriptors.MolLogP(m),rdMolDescriptors.CalcTPSA(m),rdMolDescriptors.CalcNumHBD(m),rdMolDescriptors.CalcNumHBA(m),rdMolDescriptors.CalcNumRotatableBonds(m)]
def ch08():
    toy=[]
    for s in ['CCO','CC(=O)O','c1ccccc1','CC(=O)NC']:
        m=Chem.MolFromSmiles(s); row=descriptors(m); assert np.isfinite(row).all();toy.append(dict(SMILES=s,**dict(zip(NAMES,row))))
    df=pd.DataFrame(toy);df.to_csv(OUT/'ch08_toy_descriptors.csv',index=False)
    stats={}
    for d in ('CYP3A4','hERG'):
        df=load_training(d); a=df[NAMES].to_numpy();assert np.isfinite(a).all();stats[d]={'n':len(a),'mean':dict(zip(NAMES,a.mean(axis=0).tolist())),'std_ddof0':dict(zip(NAMES,a.std(axis=0).tolist())),'constant_columns':[n for n,v in zip(NAMES,a.std(axis=0)) if v==0]}
    dump('ch08_training_descriptors.json',stats)
    fig,axs=plt.subplots(1,2,figsize=(7.5,3.4),layout='constrained');
    for ax,name in zip(axs,['MolWt','TPSA']):
        series={d:load_training(d)[name].to_numpy() for d in ('CYP3A4','hERG')}
        bins=np.linspace(min(a.min() for a in series.values()),max(a.max() for a in series.values()),25)
        for d,ls in [('CYP3A4','-'),('hERG','--')]:
            ax.hist(series[d],bins=bins,density=True,histtype='step',color='black',linestyle=ls,label=d)
        ax.set(xlabel=name+' (Da)' if name=='MolWt' else 'TPSA (Angstrom²)',ylabel='Density');ax.legend(frameon=False,fontsize=8)
    save(fig,'Figure_08_01_descriptors')

def ch09():
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True); smiles=['CCCCCCC(=O)O','CCCCCCCC(=O)O','c1ccccc1','Cc1ccccc1','CCO','CCCO']; mols=[Chem.MolFromSmiles(s) for s in smiles]; bits=[gen.GetFingerprint(m) for m in mols]; counts=[gen.GetCountFingerprint(m) for m in mols]; sim=np.array([[DataStructs.TanimotoSimilarity(a,b) for b in bits] for a in bits]); assert np.allclose(sim,sim.T) and np.allclose(np.diag(sim),1)
    pairs=pd.read_csv(IN/'03A/eda/hERG_identical_fingerprints_other_groups_TRAIN.csv');assert len(pairs)==31 and (pairs.Tanimoto==1).all()
    # Butina lower triangle, distance 1-T, teaching subset only
    distances=[1-sim[i,k] for i in range(len(bits)) for k in range(i)];clusters=Butina.ClusterData(distances,len(bits),0.4,isDistData=True);assert sorted(i for cl in clusters for i in cl)==list(range(len(bits)))
    rows=[{'smiles':s,'on_bits':b.GetNumOnBits(),'MACCS_length':len(MACCSkeys.GenMACCSKeys(m)),'murcko':MurckoScaffold.MurckoScaffoldSmiles(mol=m)} for s,m,b in zip(smiles,mols,bits)]
    dump('ch09_fingerprints.json',{'scope':'molecular representation teaching subset, no activity labels','structures':rows,'similarity':sim.tolist(),'acid_binary_T':float(sim[0,1]),'acid_count_T':float(DataStructs.TanimotoSimilarity(counts[0],counts[1])),'clusters_distance_0.4':[list(c) for c in clusters],'archived_cross_group_identical_pairs_hERG_train':len(pairs)})
    fig,ax=plt.subplots(figsize=(5.5,4.3));im=ax.imshow(sim,cmap='Greys',vmin=0,vmax=1);ax.set_xticks(range(6),[f'M{i+1}' for i in range(6)]);ax.set_yticks(range(6),[f'M{i+1}' for i in range(6)]);fig.colorbar(im,ax=ax,label='Tanimoto');
    for i in range(6):
        for k in range(6):ax.text(k,i,f'{sim[i,k]:.2f}',ha='center',va='center',color='white' if sim[i,k]>.65 else 'black',fontsize=8)
    save(fig,'Figure_09_01_similarity')
    assert pairs.iloc[0].SMILES_a==smiles[0] and pairs.iloc[0].SMILES_b==smiles[1]
    for kind in ('svg','png'):
        if kind=='svg': drawer=rdMolDraw2D.MolDraw2DSVG(1000,340,500,340)
        else: drawer=rdMolDraw2D.MolDraw2DCairo(1800,612,900,612)
        drawer.drawOptions().useBWAtomPalette();drawer.drawOptions().clearBackground=True; drawer.drawOptions().legendFontSize=28 if kind=='svg' else 50; drawer.drawOptions().bondLineWidth=2.5 if kind=='svg' else 4.5
        drawer.DrawMolecules(mols[:2],legends=['Heptanoic acid | C7H14O2','Octanoic acid | C8H16O2']);drawer.FinishDrawing()
        raw=drawer.GetDrawingText()
        if kind=='svg': (FIG/'Figure_09_02_acid_pair.svg').write_text(raw,encoding='utf-8')
        else: Image.open(io.BytesIO(raw)).convert('L').save(FIG/'Figure_09_02_acid_pair.png',dpi=(300,300))

def ch10():
    out={}; e=j('03A/03A_EDA_Summary.json')['datasets']
    for d in ('CYP3A4','hERG'):
        df=load_training(d); y=df.response.to_numpy(); X=df[NAMES].to_numpy(); assert np.isfinite(X).all() and np.isfinite(y).all(); groups=df.groupby('group_id').size(); assert len(df)==e[d]['n_train'] and len(groups)==e[d]['n_train_groups'] and int(groups.max())==e[d]['largest_train_group']['n']
        fp=np.load(IN/f'03A/data/{d}/train_features.npz',allow_pickle=False); assert np.array_equal(fp['compound_ids'],df.compound_id.to_numpy(dtype=str)); assert np.all((fp['X']==0)|(fp['X']==1)); density=fp['X'].mean(axis=1)
        assert abs(float(density.mean())-e[d]['Morgan_density']['mean'])<1e-12
        corr=df[NAMES].corr(method='spearman');corr.to_csv(OUT/f'ch10_{d}_spearman.csv');out[d]={'n':len(df),'groups':len(groups),'largest_group':int(groups.max()),'density_mean':float(density.mean())}
        if d=='CYP3A4':
            vals={'mean':float(y.mean()),'sd':float(y.std(ddof=1)),'median':float(np.median(y)),'P05':float(np.percentile(y,5)),'P95':float(np.percentile(y,95))}; assert all(abs(v-e[d]['training_pAC50'][k])<1e-10 for k,v in vals.items());out[d].update(vals)
            fig,ax=plt.subplots(figsize=(5.5,3.4));ax.hist(y,bins=20,color='.7',edgecolor='black');ax.axvline(np.median(y),color='black',ls='--',label='Median');ax.set(xlabel='pAC50 (training only)',ylabel='Count');ax.legend(frameon=False);save(fig,'Figure_10_01_activity')
        else:
            pos=int((y==1).sum());neg=int((y==0).sum());assert (pos,neg)==(227,2209);out[d].update(positive=pos,negative=neg,prevalence=pos/len(y))
            fig,ax=plt.subplots(figsize=(4.4,3.3));bars=ax.bar(['Inactive','Inhibitor'],[neg,pos],color=['white','.4'],edgecolor='black',hatch=['///','']);ax.bar_label(bars);ax.set(ylabel='Training compounds',ylim=(0,2500));save(fig,'Figure_10_02_classes')
            fig,ax=plt.subplots(figsize=(6.1,4.6));im=ax.imshow(corr,cmap='Greys',vmin=-1,vmax=1);ax.set_xticks(range(6),NAMES,rotation=50,ha='right',fontsize=8);ax.set_yticks(range(6),NAMES,fontsize=8);fig.colorbar(im,ax=ax,label='Spearman rho');
            for i in range(6):
                for k in range(6):ax.text(k,i,f'{corr.iloc[i,k]:.2f}',ha='center',va='center',color='white' if corr.iloc[i,k]>.3 else 'black',fontsize=8)
            save(fig,'Figure_10_03_correlations')
    # Group size and nearest-neighbour summaries from archived training rows.
    fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for ax,d in zip(axs,('CYP3A4','hERG')):
        g=pd.read_csv(IN/f'03A/eda/{d}_training_group_sizes.csv'); assert int(g.n.sum())==out[d]['n'] and int(g.n.max())==out[d]['largest_group']
        ax.hist(g.n,bins=[1,2,3,5,10,20,50,100,200,600],color='.65',edgecolor='black');ax.set_xscale('log');ax.set_yscale('log');ax.set(xlabel='Group size (log scale)',ylabel='Number of groups (log scale)',title=d)
    save(fig,'Figure_10_05_group_sizes')
    fig,ax=plt.subplots(figsize=(5.8,3.6)); bins=np.linspace(0,1,26)
    for d,ls in [('CYP3A4','-'),('hERG','--')]:
        t=pd.read_csv(IN/f'03A/eda/{d}_nearest_cross_group_training.csv',float_precision='round_trip');assert len(t)==out[d]['n'] and (t.group_id!=t.nearest_other_group_id).all(); assert abs(float(t.Tanimoto.median())-e[d]['nearest_other_group_Tanimoto']['median'])<1e-12
        ax.hist(t.Tanimoto,bins=bins,density=True,histtype='step',color='black',linestyle=ls,label=d)
    ax.set(xlabel='Nearest training Tanimoto outside group',ylabel='Density');ax.legend(frameon=False);save(fig,'Figure_10_06_nearest')
    # PCA strictly synthetic, explicitly illustrative; not applied to project data
    a=np.array([[1.,2.,1.],[2.,4.,2.],[3.,6.,1.],[4.,8.,2.],[5.,10.,1.]])
    z=StandardScaler().fit_transform(a); pca=PCA(n_components=2,svd_solver='full'); coords=pca.fit_transform(z); assert np.isfinite(coords).all(); out['synthetic_PCA']={'variance_ratio':pca.explained_variance_ratio_.tolist(),'scope':'synthetic five-row example; no research PCA'}
    dump('ch10_eda.json',out)
    fig,ax=plt.subplots(figsize=(4.7,3.3));ax.scatter(coords[:,0],coords[:,1],facecolors='white',edgecolors='black');ax.set(xlabel='PC1 (synthetic)',ylabel='PC2 (synthetic)');save(fig,'Figure_10_04_pca_toy')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--chapter',type=int,choices=range(5,11));args=ap.parse_args();n=verify_inputs(); labs={5:ch05,6:ch06,7:ch07,8:ch08,9:ch09,10:ch10}
    for k,fn in labs.items():
        if args.chapter is None or args.chapter==k: fn(); print(f'PASS chapter {k}')
    lock=IN/'04A/inputs/work_ready/requirements.lock.txt';expected=dict(l.strip().split('==',1) for l in lock.read_text().splitlines() if '==' in l and not l.lstrip().startswith('#'));actual={}
    for name in expected:
        try:actual[name]=version(name)
        except PackageNotFoundError:actual[name]=None
    dump('environment.json',{'python':sys.version.split()[0],'platform':platform.platform(),'package_versions':actual,'reference_exact_match':sys.version.split()[0]=='3.12.16' and expected==actual,'verified_inputs':n,'scope':'educational replay of archived training data and synthetic examples; no research training'})
if __name__=='__main__':main()
