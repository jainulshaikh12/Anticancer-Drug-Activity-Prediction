import unittest
import pandas as pd
import numpy as np
from pipeline import OUT, FEATURES, score
from predict import estimate

class Benchmark(unittest.TestCase):
    def setUp(self):
        self.p = pd.read_csv(OUT/'predictions.csv')

    def test_filters(self):
        d = pd.read_csv(OUT/'included.csv')
        self.assertEqual(len(d),245)
        self.assertTrue(d.standard_relation.eq('=').all() and d.assay_type.eq('B').all())
        self.assertTrue(d.potential_duplicate.eq(0).all() and d.data_validity_comment.isna().all())
        np.testing.assert_allclose(d.pIC50,9-np.log10(d.standard_value))

    def test_structure_groups(self):
        self.assertEqual(self.p.shape[0],190)
        self.assertEqual(self.p.measurements.sum(),245)
        self.assertTrue(self.p.structure.is_unique)
        self.assertEqual(self.p.scaffold.nunique(),53)
        self.assertEqual(self.p.groupby('scaffold').fold.nunique().max(),1)
        self.assertEqual(self.p.fold.nunique(),5)
        self.assertEqual(self.p.groupby('compound').fold.nunique().max(),1)

    def test_metrics(self):
        for r in pd.read_csv(OUT/'metrics.csv').itertuples():
            m = score(self.p.pIC50,self.p[r.model])
            np.testing.assert_allclose(list(m.values()),[r.MAE,r.RMSE,r.R2])
        for fold, rows in self.p.groupby('fold'):
            np.testing.assert_allclose(rows.Mean,self.p[self.p.fold!=fold].pIC50.mean())

    def test_features(self):
        t = pd.read_csv(OUT/'model_table.csv')
        self.assertTrue(np.isfinite(t[list(FEATURES)]).all().all())
        self.assertEqual(len(FEATURES),7)
        with self.assertRaises(ValueError):
            estimate('C.C')
        y, flags = estimate(t.structure.iloc[0])
        self.assertTrue(np.isfinite(y) and flags)
