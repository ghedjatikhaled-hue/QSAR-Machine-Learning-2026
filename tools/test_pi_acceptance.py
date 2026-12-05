"""Unit tests of the revised PI acceptance rule; no model fitting."""
import unittest
import numpy as np
import pandas as pd
from pi_acceptance import check_task,COLS,ATOL

def table():
    return pd.DataFrame([{'feature_index':i,'feature':f'feature_{i}',**{c:(v if c=='mean_importance' else 0.0) for c in COLS}} for i,v in enumerate([-0.01, -1e-16, 0.02])])

class AcceptanceTests(unittest.TestCase):
    def check(self,a,b):return check_task(a.to_dict('records'),b,len(a))
    def test_roundoff_sign_flip_passes(self):
        a=table();b=a.copy();b.loc[1,'mean_importance']=1e-16;self.assertEqual(self.check(a,b)['sign_changed_feature_indices'],[1])
    def test_identical_and_order_independent(self):
        a=table();self.assertEqual(self.check(a,a.iloc[::-1])['max_absolute_difference'],0)
    def test_reject_material_change(self):
        a=table();b=a.copy();b.loc[1,'mean_importance']=2*ATOL
        with self.assertRaises(ValueError):self.check(a,b)
    def test_reject_category_boundary_even_within_numeric_tolerance(self):
        a=table();b=a.copy();a.loc[1,'mean_importance']=0.9*ATOL;b.loc[1,'mean_importance']=1.1*ATOL
        with self.assertRaises(ValueError):self.check(a,b)
    def test_reject_changed_fold_mean(self):
        a=table();b=a.copy();b.loc[1,'fold_2_mean']=3*ATOL
        with self.assertRaises(ValueError):self.check(a,b)
    def test_reject_duplicate_or_wrong_feature_id(self):
        a=table();b=a.copy();b.loc[1,'feature_index']=0
        with self.assertRaises(ValueError):self.check(a,b)
        b=a.copy();b.loc[1,'feature']='wrong'
        with self.assertRaises(ValueError):self.check(a,b)
    def test_reject_nonfinite(self):
        a=table();b=a.copy();b.loc[1,'mean_importance']=np.nan
        with self.assertRaises(ValueError):self.check(a,b)

if __name__=='__main__':unittest.main(verbosity=2)
