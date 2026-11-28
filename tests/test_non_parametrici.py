"""Test non parametrici: wilcoxon_signed_rank, kruskal_wallis, dunn_posthoc, kendall_tau."""
import math, os, pathlib, sys, unittest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust


class NonParametriciTests(unittest.TestCase):
    def test_wilcoxon_esatto_e_approssimato(self):
        # 8 differenze senza ties -> test esatto
        d = [1.5, 2.3, -0.5, 3.1, 4.0, 2.2, 1.8, 5.1]
        r = rust.wilcoxon_signed_rank(d)
        self.assertTrue(r['exact'])
        self.assertEqual(r['n_effective'], 8)
        # Solo -0.5 ha rango 1, tutti gli altri sono positivi: W- = 1, W+ = 35
        self.assertAlmostEqual(r['w_minus'], 1.0, places=12)
        self.assertAlmostEqual(r['w_plus'], 35.0, places=12)
        self.assertAlmostEqual(r['statistic'], 1.0, places=12)
        # P(W- <= 1) = (1 + 1) / 256 = 2/256; bilaterale = 4/256 = 0.015625
        self.assertAlmostEqual(r['p_value'], 4.0 / 256.0, places=12)

        # Campioni appaiati con zeri e ties -> approssimazione normale
        x = [10.0, 12.0, 15.0, 14.0, 14.0, 18.0, 20.0, 21.0]
        y = [10.0, 11.0, 13.0, 12.0, 12.0, 15.0, 16.0, 17.0]
        rp = rust.wilcoxon_signed_rank(x, y)
        self.assertFalse(rp['exact'])
        self.assertEqual(rp['n_effective'], 7)
        self.assertLess(rp['p_value'], 0.05)

    def test_kruskal_e_dunn(self):
        g1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        g2 = [2.0, 4.0, 6.0, 8.0, 10.0]
        g3 = [10.0, 12.0, 14.0, 16.0, 18.0]

        kw = rust.kruskal_wallis([g1, g2, g3], nomi=['A', 'B', 'C'], post_hoc=True, correzione_p='holm')
        self.assertEqual(kw['df'], 2.0)
        self.assertEqual(kw['n'], 15)
        self.assertLess(kw['p_value'], 0.01)
        self.assertEqual(len(kw['post_hoc']), 3)

        # Confronto con dunn_posthoc autonomo
        ph = rust.dunn_posthoc([g1, g2, g3], nomi=['A', 'B', 'C'], correzione_p='holm')
        self.assertEqual(len(ph), 3)
        for a, b in zip(kw['post_hoc'], ph):
            self.assertAlmostEqual(a['z'], b['z'], places=12)
            self.assertAlmostEqual(a['p_adjusted'], b['p_adjusted'], places=12)
        # A vs C deve essere significativo dopo Holm
        ac = [row for row in ph if row['group1'] == 'A' and row['group2'] == 'C'][0]
        self.assertLess(ac['p_adjusted'], 0.01)

    def test_kendall_tau(self):
        # Ordine monotono perfetto senza ties: tau-b = 1.0
        r1 = rust.kendall_tau([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertAlmostEqual(r1['tau'], 1.0, places=12)
        self.assertEqual(r1['concordant'], 10)
        self.assertEqual(r1['discordant'], 0)

        # Con ties: verifica formula manuale
        x = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 3.0, 4.0, 3.0, 5.0, 6.0]
        r2 = rust.kendall_tau(x, y, variante='b')
        # Coppie totali = 15; ties x: (2,2)->n1=1; ties y: (3,3)->n2=1
        self.assertAlmostEqual(r2['tau'], (r2['concordant'] - r2['discordant']) / math.sqrt(14.0 * 14.0), places=12)
        self.assertLess(r2['p_value'], 0.05)

        r2c = rust.kendall_tau(x, y, variante='c')
        self.assertEqual(r2c['variant'], 'c')

    def test_errori(self):
        with self.assertRaises(ValueError):
            rust.wilcoxon_signed_rank([1.0, 1.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            rust.kruskal_wallis([[1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            rust.kendall_tau([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])


if __name__ == '__main__':
    unittest.main()
