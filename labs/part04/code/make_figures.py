from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from rdkit import Chem
from sklearn.metrics import precision_recall_curve
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'evidence';R=ROOT/'results';F=ROOT/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black','ytick.color':'black','axes.prop_cycle':plt.cycler(color=['black','0.35','0.65']),'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'path'})
def save(fig,name):
    fig.tight_layout();fig.savefig(F/(name+'.png'),dpi=300,facecolor='white');fig.savefig(F/(name+'.svg'),facecolor='white');plt.close(fig)
def flow(labels,name,subtitle):
    fig,ax=plt.subplots(figsize=(7.2,2.6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off');xs=np.linspace(.09,.91,len(labels));w=.15
    for i,(x,l) in enumerate(zip(xs,labels)):
        ax.add_patch(FancyBboxPatch((x-w/2,.40),w,.28,boxstyle='round,pad=0.012',fc='0.93' if i%2==0 else 'white',ec='black',lw=1.1));ax.text(x,.54,l,ha='center',va='center',fontsize=8.5)
        if i<len(xs)-1:ax.annotate('',xy=(xs[i+1]-w/2-.012,.54),xytext=(x+w/2+.012,.54),arrowprops=dict(arrowstyle='->',color='black',lw=1.1))
    ax.text(.5,.83,subtitle,ha='center',fontsize=11,fontweight='bold');ax.text(.5,.18,'Conceptual diagram — not an experimental output',ha='center',fontsize=9);save(fig,name)
flow(['Define\nendpoint','Curate\nstructures','Predict\n+ AD','Compare\ncriteria','Experimental\nfollow-up'],'Fig_19_01','Prospective screening: separate decisions')
d=pd.read_csv(E/'AD_hERG.csv',float_precision='round_trip').sort_values(['predicted','compound_id'],ascending=[False,True]);n=len(d);a=int(d.response.sum());k=np.arange(1,n+1)
fig,ax=plt.subplots(figsize=(6.5,3.8));ax.step(k,d.response.cumsum(),where='post',color='black',lw=1.6,label='RF archived ranking');ax.plot(k,k*a/n,'--',c='0.45',lw=1.5,label='Uniform expectation');
for j in (20,50,100):ax.scatter(j,d.response.iloc[:j].sum(),facecolor='white',edgecolor='black',zorder=3);ax.annotate(f'k={j}',(j,d.response.iloc[:j].sum()),xytext=(7,2),textcoords='offset points',fontsize=8)
ax.set(xlabel='Number reviewed',ylabel='Cumulative assay positives',title='hERG — retrospective known holdout (n=598)');ax.legend(loc='lower right');ax.grid(alpha=.2,color='0.7');save(fig,'Fig_19_02')
# conformers: true RDKit coordinate projections, heavy atoms only
ms=[m for m in Chem.SDMolSupplier(str(R/'ch20_conformers.sdf'),removeHs=False) if m is not None];fig,axs=plt.subplots(1,2,figsize=(6.8,3.1));
for ax,idx in zip(axs,[0,2]):
    m=ms[idx];xyz=np.asarray(m.GetConformer().GetPositions());heavy=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()>1];p=xyz[heavy]-xyz[heavy].mean(0);_,_,v=np.linalg.svd(p,full_matrices=False);xy=(xyz-xyz[heavy].mean(0))@v[:2].T
    for bond in m.GetBonds():
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if i in heavy and j in heavy:ax.plot(xy[[i,j],0],xy[[i,j],1],color='0.3',lw=1.5,zorder=1)
    for i in heavy:
        symbol=m.GetAtomWithIdx(i).GetSymbol();ax.scatter(*xy[i],s=190,c='white' if symbol=='O' else '0.84',edgecolors='black',zorder=2);ax.text(*xy[i],symbol,ha='center',va='center',fontsize=9,zorder=3)
    ax.set_title(f'Conformer {idx} (heavy atoms)');ax.set_aspect('equal');ax.set(xlabel='Projection (Å)',ylabel='Projection (Å)');ax.set_xlim(-2.8,2.8);ax.set_ylim(-1.9,1.9)
save(fig,'Fig_20_01')
fig,axs=plt.subplots(1,2,figsize=(6.8,2.6));
for ax,h,title in zip(axs,[[6,6,8],[12,20,14]],['Initial atomic number','One fixed aggregation step']):
    ax.plot([0,1,2],[0,0,0],color='black');ax.scatter([0,1,2],[0,0,0],s=600,fc='white',ec='black',zorder=3)
    for i,(s,v) in enumerate(zip(['C','C','O'],h)):ax.text(i,0,f'{s}\n{v}',ha='center',va='center',fontsize=10,zorder=4)
    ax.set_title(title,fontsize=10);ax.set(xlim=(-.6,2.6),ylim=(-.7,.7));ax.axis('off')
fig.suptitle('Ethanol graph — fixed sum, not a trained GNN',fontsize=11);save(fig,'Fig_20_02')
flow(['Raw\nsource','Audit +\nlineage','Frozen\nprotocol','Result +\nchecksum','Claim +\nlimitation'],'Fig_21_01','Trace a scientific statement')
# data mass balance real data
import json
cards=[json.loads((E/f'dataset_{t}.json').read_text()) for t in ['CYP3A4','hERG']];fig,ax=plt.subplots(figsize=(6.8,3.6));x=np.arange(2);ax.bar(x-.25,[c['raw_records'] for c in cards],width=.23,fc='0.85',ec='black',label='Raw source rows');ax.bar(x,[c['retained_source_rows'] for c in cards],width=.23,fc='white',ec='black',hatch='///',label='Retained source rows');ax.bar(x+.25,[c['unique_structures'] for c in cards],width=.23,fc='0.35',ec='black',label='Unique structures');ax.set_xticks(x,['CYP3A4','hERG']);ax.set_ylabel('Count');ax.set_title('Audit stages — rows and structures are distinct units');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=8);save(fig,'Fig_22_02')
reg=pd.read_csv(E/'reg_15_holdout.csv',float_precision='round_trip');fig,ax=plt.subplots(figsize=(5.6,4.2));ax.scatter(reg.response,reg.predicted,s=14,fc='white',ec='0.2',lw=.65);lo=min(reg.response.min(),reg.predicted.min());hi=max(reg.response.max(),reg.predicted.max());ax.plot([lo,hi],[lo,hi],'--',c='0.45',label='Identity');ax.set(xlabel='Measured pAC50',ylabel='Predicted pAC50',title='CYP3A4 — reproduced holdout (n=185)');ax.legend();save(fig,'Fig_22_01')
cla=pd.read_csv(E/'cla_15_holdout.csv',float_precision='round_trip');prec,rec,_=precision_recall_curve(cla.response,cla.predicted);fig,ax=plt.subplots(figsize=(5.8,3.9));ax.step(rec,prec,where='post',c='black',lw=1.5,label='RF (AP=0.6144)');ax.axhline(cla.response.mean(),c='0.4',ls='--',label='Prevalence (0.0953)');ax.set(xlim=(0,1),ylim=(0,1.03),xlabel='Recall',ylabel='Precision',title='hERG — reproduced holdout (n=598)');ax.legend();save(fig,'Fig_22_03')
