"""Test di fisher_esatto, mcnemar, chi2_yates, g_test e associazione_tabella.
Riferimenti: valori calcolati con SciPy (fisher_exact, odds_ratio condizionale, chi2_contingency,
binomtest, association) e formule esplicite; le costanti sono incorporate, SciPy non serve per eseguire
i test. CPython >=3.10, solo libreria standard. PJ_NATIVE_PATH seleziona una build."""
import math, os, pathlib, sys, unittest
PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust

# [tabella, alternativa, p-value, odds ratio condizionale, ci_lower, ci_upper (None = infinito)]
FISHER = [
    [[[3, 1], [1, 3]], 'two-sided', 0.48571428571428565, 6.408319658199662, 0.21173559544657966, 626.2435305888141],
    [[[3, 1], [1, 3]], 'less', 0.9857142857142858, 6.408319658199662, 0.0, 306.2368078586386],
    [[[3, 1], [1, 3]], 'greater', 0.24285714285714283, 6.408319658199662, 0.3135737675049858, None],
    [[[10, 3], [2, 15]], 'two-sided', 0.0005367241191434357, 21.305317556750314, 2.753382788249325, 301.462337971514],
    [[[10, 3], [2, 15]], 'less', 0.9999845190186861, 21.305317556750314, 0.0, 200.2204493587685],
    [[[10, 3], [2, 15]], 'greater', 0.000465180943362905, 21.305317556750314, 3.509270053843319, None],
    [[[1, 9], [11, 3]], 'two-sided', 0.0027594561852200836, 0.037209084832381056, 0.0006360029488741693, 0.4258664756963734],
    [[[1, 9], [11, 3]], 'less', 0.0013797280926100418, 0.037209084832381056, 0.0, 0.32600296913222926],
    [[[1, 9], [11, 3]], 'greater', 0.9999663480953022, 0.037209084832381056, 0.0012948958389639724, None],
    [[[0, 5], [4, 2]], 'two-sided', 0.0606060606060606, 0.0, 0.0, 1.3639501358765498],
    [[[0, 5], [4, 2]], 'less', 0.04545454545454545, 0.0, 0.0, 0.9484220659794593],
    [[[0, 5], [4, 2]], 'greater', 1.0, 0.0, 0.0, None],
    [[[20, 30], [25, 25]], 'two-sided', 0.4215517724615269, 0.6693933078363379, 0.27988669221777035, 1.583173474347691],
    [[[20, 30], [25, 25]], 'less', 0.21077588623076346, 0.6693933078363379, 0.0, 1.396700429819263],
    [[[20, 30], [25, 25]], 'greater', 0.886177417618429, 0.6693933078363379, 0.31840496899113035, None],
    [[[2, 0], [0, 3]], 'two-sided', 0.10000000000000002, math.inf, 0.364742875905688, None],
    [[[2, 0], [0, 3]], 'less', 1.0, math.inf, 0.0, None],
    [[[2, 0], [0, 3]], 'greater', 0.10000000000000002, math.inf, 0.5854757055071481, None],
    [[[500, 400], [300, 600]], 'two-sided', 2.5272458336208166e-21, 2.498684558936705, 2.0558042860758006, 3.0405003198569314],
    [[[40, 10], [5, 45]], 'two-sided', 7.275083988752144e-13, 34.043816683019976, 10.22303567060518, 139.97216663724885],
]
# [tabella, stat con correzione, p, stat senza correzione, p, p esatto binomiale]
MCNEMAR = [
    [[[794, 86], [150, 570]], 16.81779661016949, 4.114562281345944e-05, 17.35593220338983, 3.099293441045215e-05, 3.7159361395713866e-05],
    [[[10, 5], [5, 10]], 0.0, 1.0, 0.0, 1.0, 1.0],
    [[[20, 0], [7, 3]], 5.142857142857143, 0.02334220201289086, 7.0, 0.008150971593502705, 0.015625],
    [[[30, 12], [4, 9]], 3.0625, 0.08011831372763421, 4.0, 0.04550026389635857, 0.076812744140625],
]
YATES = [
    [[[12, 5], [3, 10]], 4.886877828054299, 0.027061581911647092],
    [[[20, 15], [10, 25]], 4.725, 0.029727183306054526],
    [[[3, 9], [8, 2]], 4.583333333333334, 0.03228435391076682],
]
# [tabella, G, p, q di Williams, G corretto, p corretto]
GTEST = [
    [[[10, 20, 30], [20, 15, 10]], 12.429472990872595, 0.0019997432224568767, 1.0198826058201058, 12.187160482924241, 0.0022573127057287598],
    [[[5, 0, 12], [8, 9, 3], [2, 6, 7]], 21.70177999537448, 0.00022975729906486998, 1.054019988725871, 20.58953362128189, 0.0003818711513849011],
    [[[30, 10], [15, 25]], 11.738402542090084, 0.0006122355097410267, 1.0191468253968254, 11.517871860631562, 0.0006893025729968414],
]
# [tabella, chi2, V di Cramer, coefficiente di contingenza]
ASSOC = [
    [[[30, 10], [15, 25]], 11.42857142857143, 0.37796447300922725, 0.3535533905932738],
    [[[12, 0], [5, 9]], 11.798319327731095, 0.6736330697086078, 0.5586937697197808],
    [[[10, 20, 30], [20, 15, 10]], 12.152777777777777, 0.34020690871988585, 0.3220783132004154],
    [[[5, 0, 12], [8, 9, 3], [2, 6, 7]], 16.282055852644085, 0.3956743981512412, 0.48831641757738103],
]
# Misure 2x2: tabella -> phi, OR(+CI), RR(+CI), RD(+CI), correzione di continuita'
ASSOC22 = {
    ((30, 10), (15, 25)): dict(phi=0.3779644730092272, orr=4.999999999999999, or_lo=1.9141153873071528,
                               or_hi=13.060863606122986, rr=2.0, rr_lo=1.29031440085543, rr_hi=3.1000196520694105,
                               rd=0.375, rd_lo=0.1737156588318198, rd_hi=0.5762843411681802, zero=False),
    ((12, 0), (5, 9)): dict(phi=0.6736330697086078, orr=43.18181818181818, or_lo=2.116898031053631,
                            or_hi=880.8499011922229, rr=2.6223776223776225, rr_lo=1.3366417011569172,
                            rr_hi=5.144882423161502, rd=0.6428571428571428, rd_lo=0.3918637470442172,
                            rd_hi=0.8938505386700684, zero=True),
}


def bergsma(chi2, n, r, c):
    """V di Cramer corretto per il bias (Bergsma 2013), implementato qui in modo indipendente."""
    phi2 = max(0.0, chi2 / n - (r - 1) * (c - 1) / (n - 1))
    rk = r - (r - 1) ** 2 / (n - 1)
    ck = c - (c - 1) ** 2 / (n - 1)
    return math.sqrt(phi2 / min(rk - 1, ck - 1))


class ContingencyTests(unittest.TestCase):
    def close(self, a, b, tol=1e-9):
        if b is None or (isinstance(b, float) and math.isinf(b)):
            self.assertTrue(a == math.inf, f'{a!r} != inf')
        elif b == 0.0:
            self.assertAlmostEqual(a, 0.0, places=12)
        else:
            self.assertTrue(math.isclose(a, b, rel_tol=tol), f'{a!r} != {b!r}')

    def test_fisher_contro_scipy(self):
        for tabella, alt, p, odds, lo, hi in FISHER:
            with self.subTest(tabella=tabella, alt=alt):
                r = rust.fisher_esatto(tabella, alternativa=alt)
                self.close(r['p_value'], p)
                self.close(r['odds_ratio'], odds)
                self.close(r['ci_lower'], lo)
                self.close(r['ci_upper'], hi)
                self.assertEqual(r['alternative'], alt)

    def test_fisher_livello_90(self):
        r = rust.fisher_esatto([[10, 3], [2, 15]], livello=0.90)
        self.close(r['ci_lower'], 3.509270053843322)
        self.close(r['ci_upper'], 200.22044935876846)

    def test_fisher_odds_ratio_campionario(self):
        self.assertAlmostEqual(rust.fisher_esatto([[10, 3], [2, 15]])['sample_odds_ratio'], 10 * 15 / 6)
        self.assertEqual(rust.fisher_esatto([[2, 0], [0, 3]])['sample_odds_ratio'], math.inf)

    def test_mcnemar(self):
        for tabella, sc, pc, su, pu, pe in MCNEMAR:
            with self.subTest(tabella=tabella):
                r = rust.mcnemar(tabella)
                self.close(r['statistic'], sc)
                self.close(r['p_value'], pc)
                self.close(r['p_exact'], pe)
                r = rust.mcnemar(tabella, correzione=False)
                self.close(r['statistic'], su)
                self.close(r['p_value'], pu)
                self.assertFalse(r['correction'])
                self.assertEqual(r['n_discordant'], tabella[0][1] + tabella[1][0])

    def test_yates(self):
        for tabella, chi2, p in YATES:
            with self.subTest(tabella=tabella):
                r = rust.chi2_yates(tabella)
                self.close(r['chi2'], chi2)
                self.close(r['p_value'], p)
                self.assertEqual(r['df'], 1)
                # senza correzione coincide con la funzione storica
                self.assertLess(r['chi2'], rust.contingenza(tabella)['chi2'])

    def test_g_test(self):
        for tabella, g, p, q, gw, pw in GTEST:
            with self.subTest(tabella=tabella):
                r = rust.g_test(tabella)
                self.close(r['g'], g)
                self.close(r['p_value'], p)
                self.assertEqual(r['williams_q'], 1.0)
                rw = rust.g_test(tabella, williams=True)
                self.close(rw['williams_q'], q)
                self.close(rw['g'], gw)
                self.close(rw['p_value'], pw)

    def test_associazione(self):
        for tabella, chi2, v, cc in ASSOC:
            with self.subTest(tabella=tabella):
                r = rust.associazione_tabella(tabella)
                n = sum(map(sum, tabella))
                self.close(r['chi2'], chi2)
                self.close(r['cramers_v'], v)
                self.close(r['contingency_coefficient'], cc)
                self.close(r['cramers_v_corrected'], bergsma(chi2, n, len(tabella), len(tabella[0])))
                self.assertEqual('phi' in r, len(tabella) == 2 and len(tabella[0]) == 2)

    def test_associazione_2x2(self):
        for chiave, atteso in ASSOC22.items():
            tabella = [list(riga) for riga in chiave]
            with self.subTest(tabella=tabella):
                r = rust.associazione_tabella(tabella)
                self.close(r['phi'], atteso['phi'])
                for k_rust, k_att in [('odds_ratio', 'orr'), ('or_ci_lower', 'or_lo'), ('or_ci_upper', 'or_hi'),
                                      ('risk_ratio', 'rr'), ('rr_ci_lower', 'rr_lo'), ('rr_ci_upper', 'rr_hi'),
                                      ('risk_difference', 'rd'), ('rd_ci_lower', 'rd_lo'), ('rd_ci_upper', 'rd_hi')]:
                    self.close(r[k_rust], atteso[k_att], 1e-10)
                self.assertEqual(r['continuity_added'], atteso['zero'])

    def test_funzione_storica_invariata(self):
        r = rust.contingenza([[30, 10], [15, 25]])
        self.close(r['chi2'], 11.42857142857143)

    def test_errori(self):
        casi = [
            lambda: rust.fisher_esatto([[1, 2, 3], [4, 5, 6]]),
            lambda: rust.fisher_esatto([[1, 2], [3, -4]]),
            lambda: rust.fisher_esatto([[1.5, 2], [3, 4]]),
            lambda: rust.fisher_esatto([[0, 0], [3, 4]]),
            lambda: rust.fisher_esatto([[1, 2], [3, 4]], alternativa='x'),
            lambda: rust.fisher_esatto([[1, 2], [3, 4]], livello=1.0),
            lambda: rust.mcnemar([[5, 0], [0, 7]]),
            lambda: rust.mcnemar([[1, 2, 3], [4, 5, 6]]),
            lambda: rust.chi2_yates([[1, 2, 3], [4, 5, 6]]),
            lambda: rust.g_test([[0, 0], [3, 4]]),
            lambda: rust.associazione_tabella([[1, 2], [3, 4]], livello=0.0),
        ]
        for i, fn in enumerate(casi):
            with self.subTest(caso=i), self.assertRaises(ValueError):
                fn()


if __name__ == '__main__':
    unittest.main()
