"""Estimate an experimental pIC50 for one supplied structure."""
import argparse
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from pipeline import OUT, FEATURES, describe, models

def estimate(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('Provide one connected molecule as a SMILES string.')
    table = pd.read_csv(OUT/'model_table.csv')
    x = table[list(FEATURES)]
    row = pd.DataFrame([describe(smiles)])
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or 'acyclic'
    warnings = []
    if Chem.MolToSmiles(mol) in set(table.structure):
        warnings.append('This structure is in the training data. See predictions.csv for held-out results.')
    if scaffold not in set(table.scaffold):
        warnings.append('Unseen scaffold.')
    outside = (row.iloc[0] < x.min()) | (row.iloc[0] > x.max())
    if outside.any():
        warnings.append('Outside observed range: '+', '.join(outside[outside].index))
    model = models()['Forest'].fit(x,table.pIC50)
    return float(model.predict(row)[0]), warnings

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('smiles')
    result, flags = estimate(parser.parse_args().smiles)
    print(f'Exploratory EGFR binding pIC50 estimate: {result:.2f}')
    print('Cross-validated MAE about 0.97 log units. No clinical interpretation.')
    for flag in flags:
        print(flag)
