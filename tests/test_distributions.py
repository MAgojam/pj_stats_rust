"""Test di A1 (quantile normale raffinato) e B1 (distribuzioni esposte a Python).
Riferimenti indipendenti: statistics.NormalDist e forme chiuse (chi2 con df=2, F con df1=2, F(1,d)=t^2,
chi2(1)=normale^2). CPython >=3.10, solo libreria standard. PJ_NATIVE_PATH seleziona una build."""
import math, os, pathlib, statistics, sys, unittest
PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust

ND = statistics.NormalDist()


class DistributionTests(unittest.TestCase):
    def rel(self, a, b, tol=1e-11):
        self.assertTrue(math.isclose(a, b, rel_tol=tol, abs_tol=1e-300), f'{a!r} != {b!r}')

    def test_normale_quantile_precisione_piena(self):
        # Prima del raffinamento l'errore era ~1e-9; ora deve restare sotto 1e-12 anche nelle code.
        for p in [1e-300, 1e-100, 1e-20, 1e-10, 1e-5, 0.001, 0.02425, 0.1, 0.3, 0.5, 0.7, 0.975, 0.995, 1 - 1e-9]:
            if p == 0.5:
                self.assertEqual(rust.normale_quantile(p), 0.0)
            else:
                self.rel(rust.normale_quantile(p), ND.inv_cdf(p), 1e-12)

    def test_normale_cdf_sf(self):
        for x in [-30.0, -10.0, -3.0, -0.5, 0.0, 0.7, 4.0, 12.0]:
            # NormalDist.cdf in CPython 3.13 uses (1+erf)/2 and loses tiny
            # lower tails entirely. erfc is the independent stable oracle.
            self.rel(rust.normale_cdf(x), .5*math.erfc(-x/math.sqrt(2)), 1e-11)
            self.rel(rust.normale_sf(x), .5*math.erfc(x/math.sqrt(2)), 1e-11)
        self.assertEqual(rust.normale_cdf(float('inf')), 1.0)
        self.assertEqual(rust.normale_cdf(float('-inf')), 0.0)

    def test_t(self):
        # Valore di riferimento calcolato con mpmath a 40 cifre
        self.rel(rust.t_quantile(0.975, 10), 2.2281388519862747, 1e-12)
        for df in (1, 2.5, 7, 30, 1000):
            for p in (0.001, 0.2, 0.5, 0.9, 0.999):
                q = rust.t_quantile(p, df)
                self.assertAlmostEqual(rust.t_cdf(q, df), p, places=12)
                self.assertAlmostEqual(rust.t_sf(q, df), 1 - p, places=12)
        # t con molti gradi di liberta' tende alla normale (differenza attesa ~ (z^3+z)/(4 df))
        self.rel(rust.t_quantile(0.975, 1e5), ND.inv_cdf(0.975), 1e-4)

    def test_chi2(self):
        for x in (0.1, 1.0, 5.0, 30.0):  # df=2: forma chiusa
            self.rel(rust.chi2_sf(x, 2), math.exp(-x / 2), 1e-12)
            self.rel(rust.chi2_cdf(x, 2), -math.expm1(-x / 2), 1e-12)
        for p in (0.05, 0.5, 0.95, 0.999999):
            self.rel(rust.chi2_quantile(p, 2), -2 * math.log1p(-p), 1e-11)
            # chi2(1) = normale^2 (per p piccolo (1+p)/2 perde cifre: caso coperto sotto)
            self.rel(rust.chi2_quantile(p, 1), ND.inv_cdf((1 + p) / 2) ** 2, 1e-10)
        self.rel(rust.chi2_quantile(1e-6, 2), -2 * math.log1p(-1e-6), 1e-11)
        # chi2(1) con p piccolo: valore mpmath a 40 cifre
        self.rel(rust.chi2_quantile(1e-6, 1), 1.5707963267957191e-12, 1e-11)
        self.assertEqual(rust.chi2_cdf(-1.0, 3), 0.0)
        self.assertEqual(rust.chi2_sf(-1.0, 3), 1.0)
        self.assertEqual(rust.chi2_quantile(0.0, 3), 0.0)
        self.assertEqual(rust.chi2_quantile(1.0, 3), math.inf)

    def test_f(self):
        for x, d2 in [(0.5, 3), (3.0, 10), (12.0, 7)]:  # df1=2: forma chiusa
            self.rel(rust.f_sf(x, 2, d2), (1 + 2 * x / d2) ** (-d2 / 2), 1e-12)
        for p in (0.05, 0.5, 0.95, 0.999):
            for d2 in (3, 12, 80):
                # F(1,d) = t^2
                self.rel(rust.f_quantile(p, 1, d2), rust.t_quantile((1 + p) / 2, d2) ** 2, 1e-10)
                q = rust.f_quantile(p, 5, d2)
                self.assertAlmostEqual(rust.f_cdf(q, 5, d2), p, places=12)
                self.assertAlmostEqual(rust.f_cdf(q, 5, d2) + rust.f_sf(q, 5, d2), 1.0, places=13)
        self.assertEqual(rust.f_cdf(0.0, 3, 5), 0.0)
        self.assertEqual(rust.f_sf(-2.0, 3, 5), 1.0)

    def test_liste_e_nan(self):
        valori = [0.1, 0.5, 0.9]
        self.assertEqual(rust.normale_quantile(valori), [rust.normale_quantile(v) for v in valori])
        self.assertEqual(rust.chi2_sf([1, 2, 3], 4), [rust.chi2_sf(v, 4) for v in (1, 2, 3)])
        self.assertIsInstance(rust.t_cdf(1, 5), float)
        self.assertTrue(math.isnan(rust.normale_cdf(float('nan'))))
        self.assertTrue(math.isnan(rust.normale_quantile(float('nan'))))
        self.assertEqual(rust.t_cdf([], 5), [])

    def test_errori(self):
        invalidi = [lambda: rust.t_cdf(1.0, 0), lambda: rust.chi2_sf(1.0, -2), lambda: rust.f_cdf(1.0, 1, float('nan')),
                    lambda: rust.f_quantile(0.5, float('inf'), 3), lambda: rust.normale_quantile(1.5),
                    lambda: rust.t_quantile([0.2, -0.1], 5), lambda: rust.normale_cdf('abc'),
                    lambda: rust.chi2_quantile(0.5, 0)]
        for fn in invalidi:
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn()


if __name__ == '__main__':
    unittest.main()
