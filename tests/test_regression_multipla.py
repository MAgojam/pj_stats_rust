"""Test di regressione_multipla (OLS con QR, R2, F, SE classici e HC3, VIF, diagnostiche)."""
import math, os, pathlib, sys, unittest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust


class RegressioneMultiplaTests(unittest.TestCase):
    def test_ols_e_hc3_e_vif(self):
        # Modello con 2 predittori non collineari
        x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        x2 = [2.0, 1.0, 4.0, 3.0, 5.0, 2.0, 6.0, 4.0]
        y = [3.1, 4.2, 7.8, 8.1, 11.5, 10.2, 15.8, 15.1]

        r = rust.regressione_multipla(y, [x1, x2], nomi=['ore', 'pratica'], diagnostica=True)
        self.assertEqual(r['n'], 8)
        self.assertEqual(r['df_model'], 2)
        self.assertEqual(r['df_residual'], 5)
        self.assertTrue(r['intercept'])
        self.assertTrue(r['hc3_available'])
        self.assertGreater(r['r_squared'], 0.98)
        self.assertGreater(r['r_squared_adj'], 0.97)
        self.assertLess(r['f_p_value'], 1e-4)

        # Confronto con regressione semplice su un solo predittore
        r1 = rust.regressione_multipla(y, [x1], nomi=['ore'])
        s1 = rust.regressione_lineare(x1, y)
        self.assertAlmostEqual(r1['r_squared'], s1['r2'], places=10)
        self.assertAlmostEqual(r1['coefficients'][0]['estimate'], s1['intercetta'], places=10)
        self.assertAlmostEqual(r1['coefficients'][1]['estimate'], s1['pendenza'], places=10)
        self.assertAlmostEqual(r1['coefficients'][1]['vif'], 1.0, places=12)

        # Diagnostiche: somma dei leverage = k = 3, somma residui ~ 0
        self.assertAlmostEqual(sum(r['leverage']), 3.0, places=10)
        self.assertAlmostEqual(sum(r['residuals']), 0.0, places=10)
        self.assertEqual(len(r['cooks_distance']), 8)
        self.assertEqual(len(r['standardized_residuals']), 8)

    def test_errori_input(self):
        with self.assertRaises(ValueError):
            rust.regressione_multipla([1.0, 2.0, 3.0], [])
        with self.assertRaises(ValueError):
            rust.regressione_multipla([1.0, 2.0, 3.0], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            # Collinearita' esatta
            x = [1.0, 2.0, 3.0, 4.0, 5.0]
            rust.regressione_multipla([2.0, 4.0, 6.0, 8.0, 10.1], [x, [2.0 * v for v in x]])


if __name__ == '__main__':
    unittest.main()
