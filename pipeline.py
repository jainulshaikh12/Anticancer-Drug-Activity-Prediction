"""Offline EGFR benchmark. Run from any directory with python pipeline.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors as D
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.base import clone

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
FEATURES = dict(Molecular_Weight=D.MolWt, LogP=D.MolLogP, HBD=D.NumHDonors,
                HBA=D.NumHAcceptors, TPSA=D.TPSA, Rotatable_Bonds=D.NumRotatableBonds,
                Aromatic_Rings=D.NumAromaticRings)
ID = 'molecule_chembl_id'

def describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError('Missing or unreadable structure')
    return {key: func(mol) for key, func in FEATURES.items()}

def prepare():
    raw = pd.read_csv(ROOT/'data/egfr_raw_data.csv')
    assert raw.activity_id.is_unique and raw.target_chembl_id.eq('CHEMBL203').all()
    raw.dropna(axis=1, how='all').to_csv(OUT/'egfr_quality_checked.csv', index=False)
    pairs = raw[[ID,'canonical_smiles']].drop_duplicates().copy()
    assert pairs[ID].is_unique
    desc = pd.DataFrame(pairs.canonical_smiles.map(describe).tolist(), index=pairs.index)
    pairs = pairs.join(desc)
    pairs.to_csv(OUT/'molecular_descriptors.csv', index=False)
    desc.describe().T.to_csv(OUT/'descriptor_statistics.csv')
    desc.corr().to_csv(OUT/'descriptor_correlation.csv')
    value = pd.to_numeric(raw.standard_value, errors='coerce')
    checks = {
        'Human EGFR, IC50 in nM': raw.target_organism.eq('Homo sapiens') &
            raw.standard_type.eq('IC50') & raw.standard_units.eq('nM'),
        'Binding assays only': raw.assay_type.eq('B'),
        'Exact, positive finite values': raw.standard_relation.eq('=') & (value>0) & np.isfinite(value),
        'No potential duplicate flag': raw.potential_duplicate.eq(0),
        'No validity comment': raw.data_validity_comment.isna(),
        'Parent ID present': raw.parent_molecule_chembl_id.notna()
    }
    keep = pd.Series(True, index=raw.index)
    audit = [('All records', len(raw))]
    reason = pd.Series('Included', index=raw.index)
    for label, mask in checks.items():
        reason.loc[keep & ~mask] = 'Failed: '+label
        keep &= mask
        audit.append((label, int(keep.sum())))
    raw[['activity_id',ID]].assign(decision=reason).to_csv(OUT/'decisions.csv', index=False)
    clean = raw.loc[keep].copy()
    clean['pIC50'] = 9 - np.log10(value.loc[keep])
    # Use the largest fragment for each parent. Group stereoisomers together.
    def fragment(s):
        parts = Chem.GetMolFrags(Chem.MolFromSmiles(s), asMols=True)
        return Chem.MolToSmiles(max(parts, key=lambda m: m.GetNumHeavyAtoms()))
    clean['structure'] = clean.canonical_smiles.map(fragment)
    if clean.groupby('parent_molecule_chembl_id').structure.nunique().max()>1:
        raise ValueError('Conflicting parent structures require review')
    clean.to_csv(OUT/'included.csv', index=False)
    table = clean.groupby('structure',as_index=False).agg(
        compound=('parent_molecule_chembl_id','first'), pIC50=('pIC50','median'),
        measurements=('activity_id','size'), assays=('assay_chembl_id','nunique'))
    table['scaffold'] = table.structure.map(
        lambda s: MurckoScaffold.MurckoScaffoldSmiles(smiles=s) or 'acyclic')
    table = table.join(pd.DataFrame(table.structure.map(describe).tolist()))
    audit.append(('Distinct structures after aggregation',len(table)))
    pd.DataFrame(audit, columns=['stage','remaining']).to_csv(OUT/'audit.csv', index=False)
    table.to_csv(OUT/'model_table.csv',index=False)
    return table

def models():
    return {'Mean': DummyRegressor(), 'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1)),
            'Forest': RandomForestRegressor(n_estimators=200,min_samples_leaf=3,
                                             random_state=42,n_jobs=1)}

def score(y, p):
    return dict(MAE=mean_absolute_error(y,p), RMSE=root_mean_squared_error(y,p),
                R2=r2_score(y,p))

def evaluate(table):
    X, y = table[list(FEATURES)], table.pIC50
    pred = table[['compound','structure','scaffold','pIC50','measurements']].copy()
    scores = []
    for fold,(tr,te) in enumerate(GroupKFold(5).split(X,y,table.scaffold),1):
        assert set(table.scaffold.iloc[tr]).isdisjoint(table.scaffold.iloc[te])
        pred.loc[te,'fold'] = fold
        for name, estimator in models().items():
            p = clone(estimator).fit(X.iloc[tr],y.iloc[tr]).predict(X.iloc[te])
            pred.loc[te,name] = p
            scores.append(dict(model=name,fold=fold,n=len(te),**score(y.iloc[te],p)))
    pred['fold'] = pred.fold.astype(int)
    pred.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(scores).to_csv(OUT/'fold_metrics.csv',index=False)
    stats = pd.DataFrame([dict(model=k,**score(y,pred[k])) for k in models()])
    stats.to_csv(OUT/'metrics.csv',index=False)
    return pred,stats

if __name__=='__main__':
    table = prepare()
    pred,stats = evaluate(table)
    print(pd.read_csv(OUT/'audit.csv').to_string(index=False))
    print(stats.round(3).to_string(index=False))
    from report import render
    render(pred,stats)
