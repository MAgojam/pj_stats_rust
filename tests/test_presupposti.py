"""Test dei presupposti: shapiro_wilk e levene (Brown-Forsythe, Levene classico, media troncata)."""
import math, os, pathlib, statistics, sys, unittest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust


def anova_1way_f(groups):
    k = len(groups)
    n = sum(len(g) for g in groups)
    gm = sum(sum(g) for g in groups) / n
    ss_b = sum(len(g) * (sum(g) / len(g) - gm) ** 2 for g in groups)
    ss_w = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups)
    return (ss_b / (k - 1)) / (ss_w / (n - k))


class PresuppostiTests(unittest.TestCase):
    def test_shapiro_wilk_n3_esatto(self):
        x = [1.0, 2.0, 10.0]
        r = rust.shapiro_wilk(x)
        # Per n=3, a = [-1/sqrt(2), 0, 1/sqrt(2)] -> W = ((10-1)/sqrt(2))^2 / ss
        m = sum(x) / 3.0
        ss = sum((v - m) ** 2 for v in x)
        w_exp = ((10.0 - 1.0) / math.sqrt(2.0)) ** 2 / ss
        p_exp = 1.0 - (6.0 / math.pi) * (math.asin(math.sqrt(w_exp)) - math.asin(math.sqrt(0.75)))
        self.assertAlmostEqual(r['statistic'], w_exp, places=12)
        self.assertAlmostEqual(r['p_value'], p_exp, places=12)

    def test_shapiro_wilk_normale_e_asimmetrico(self):
        norm = [1.2, 2.3, 2.5, 3.1, 3.3, 3.8, 4.1, 4.4, 5.0, 6.2]
        r_norm = rust.shapiro_wilk(norm)
        self.assertGreater(r_norm['statistic'], 0.90)
        self.assertGreater(r_norm['p_value'], 0.05)

        skewed = [1.0] * 12 + [50.0, 100.0]
        r_skew = rust.shapiro_wilk(skewed)
        self.assertLess(r_skew['p_value'], 0.001)

    def test_levene_centri(self):
        g1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        g2 = [10.0, 12.0, 15.0, 18.0, 22.0]
        g3 = [3.0, 3.5, 4.0, 4.5, 5.0]

        for centro, fn in [
            ('median', statistics.median),
            ('mean', statistics.mean),
        ]:
            z = [[abs(v - fn(g)) for v in g] for g in (g1, g2, g3)]
            f_exp = anova_1way_f(z)
            r = rust.levene([g1, g2, g3], centro=centro)
            self.assertAlmostEqual(r['statistic'], f_exp, places=10)
            self.assertEqual(r['df1'], 2.0)
            self.assertEqual(r['df2'], 12.0)
            self.assertAlmostEqual(r['p_value'], rust.f_sf(f_exp, 2.0, 12.0), places=10)

        r_trim = rust.levene([g1, g2, g3], centro='trimmed')
        self.assertGreater(r_trim['statistic'], 0.0)

    def test_errori(self):
        with self.assertRaises(ValueError):
            rust.shapiro_wilk([1.0, 2.0])
        with self.assertRaises(ValueError):
            rust.shapiro_wilk([5.0, 5.0, 5.0, 5.0])
        with self.assertRaises(ValueError):
            rust.levene([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            rust.levene([[1.0, 2.0], [3.0, 4.0]], centro='invalid')


if __name__ == '__main__':
    unittest.main()
