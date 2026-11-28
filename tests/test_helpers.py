"""Test degli helper Python (pj_helpers). CPython >=3.10, solo libreria standard.
PJ_NATIVE_PATH seleziona una build preparata (cartella che contiene il pacchetto pj_stats_rust)."""
import math, os, pathlib, sys, unittest
PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust
from pj_stats_rust import pj_helpers as h


class HelperTests(unittest.TestCase):
    def test_loader_keeps_native_api(self):
        self.assertTrue(hasattr(rust, 'descrittive_complete'))
        self.assertIsInstance(rust.__version__, str)
        self.assertIs(rust.pj_helpers, h)

    def test_numero(self):
        self.assertEqual(h.numero('3.5'), 3.5)
        for bad in (None, True, 'abc', math.inf, -math.inf, math.nan, []):
            self.assertTrue(math.isnan(h.numero(bad)), repr(bad))

    def test_colonne_numeriche_preserva_posizioni(self):
        data = {'a': [1, None, '3', 4.5, 6], 'b': ['u', 'v', 'u', 'v', 'u'], 'c': [1, 2]}
        out = h.colonne_numeriche(data, min_validi=3)
        self.assertEqual(list(out), ['a'])
        self.assertEqual(len(out['a']), 5)
        self.assertEqual(out['a'][0], 1.0)
        self.assertEqual(out['a'][2], 3.0)
        self.assertTrue(math.isnan(out['a'][1]))

    def test_colonne_categoriche(self):
        data = {'g': [' A', 'A', 'B', 'B ', None, ''], 'raro': ['A', 'B', 'B', 'B', 'B', 'B']}
        out = h.colonne_categoriche(data)
        self.assertEqual(list(out), ['g'])
        self.assertEqual(out['g'], ['A', 'A', 'B', 'B', None, None])
        self.assertEqual(h.colonne_categoriche(data, escludi=('g',)), {})

    def test_casi_completi(self):
        cols = {'x': [1, 2, None, 4, 5], 'y': [1, 'a', 3, 4, math.nan]}
        puliti, g, indici = h.casi_completi(cols, ['a', 'b', 'a', None, 'b'])
        self.assertEqual(indici, [0])
        self.assertEqual(puliti, {'x': [1.0], 'y': [1.0]})
        self.assertEqual(g, ['a'])
        with self.assertRaises(ValueError):
            h.casi_completi({'x': [1, 2], 'y': [1]})
        self.assertIsNone(h.casi_completi({'x': [1.0, 2.0]})[1])

    def test_riepilogo_variabili_coincide_con_rust(self):
        valori = [18.5, 22.0, None, 24.5, 19.0, 28.0]
        riga = h.riepilogo_variabili({'v': valori})[0]
        atteso = rust.descrittive_complete([18.5, 22.0, 24.5, 19.0, 28.0])
        self.assertEqual(riga['n_mancanti'], 1)
        for k, v in atteso.items():
            self.assertEqual(riga[k], v)
        self.assertEqual(h.riepilogo_variabili({'v': [1.0, None]})[0]['n'], 1)

    def test_descrittive_per_gruppo(self):
        y = [1.0, 2.0, 3.0, 10.0, 12.0, 11.0, 7.0]
        g = ['A', 'A', 'A', 'B', 'B', 'B', 'C']
        righe = h.descrittive_per_gruppo(y, g)
        self.assertEqual([r['Gruppo'] for r in righe], ['A', 'B', 'C'])
        self.assertEqual(righe[0]['media'], rust.descrittive_complete([1.0, 2.0, 3.0])['media'])
        self.assertEqual(righe[2], {'Gruppo': 'C', 'n': 1})

    def test_confronti_a_coppie(self):
        y = [5.1, 4.9, 4.7, 4.6, 7.0, 6.4, 6.9, 5.5, 6.3, 5.8, 7.1, 6.3]
        g = ['s'] * 4 + ['v'] * 4 + ['w'] * 4
        righe = h.confronti_a_coppie(y, g, metodo_p='holm')
        self.assertEqual([(r['Gruppo_1'], r['Gruppo_2']) for r in righe], [('s', 'v'), ('s', 'w'), ('v', 'w')])
        attesi = rust.correggi_p([r['p_value'] for r in righe], metodo='holm')
        for r, p in zip(righe, attesi):
            self.assertEqual(r['p_corretto'], p)
            self.assertTrue(r['p_value'] <= r['p_corretto'] <= 1.0)
        with self.assertRaises(ValueError):
            h.confronti_a_coppie([1.0, 2.0, 3.0], ['a', 'a', 'a'])

    def test_bootstrap_per_variabile(self):
        colonne = {'a': [1.0, 2.0, 4.0, 7.0, None, 11.0], 'b': [5.0, 6.0, 5.5, 8.0, 7.0, 6.5]}
        righe = h.bootstrap_per_variabile(colonne, statistica='mediana', metodo='percentile', n_reps=300, seed=9)
        self.assertEqual([r['Variabile'] for r in righe], ['a', 'b'])
        self.assertEqual(righe[0]['n'], 5)
        diretto = rust.bootstrap_ci([1.0, 2.0, 4.0, 7.0, 11.0], statistica='mediana', metodo='percentile',
                                    n_reps=300, seed=9)
        self.assertEqual(righe[0]['ci_lower'], diretto['ci_lower'])
        self.assertNotIn('z0', righe[0])
        completo = h.bootstrap_per_variabile(colonne, metodo='bca', n_reps=300, completo=True)
        self.assertIn('z0', completo[1])

    def test_etichette_en(self):
        righe = h.etichette_en([{'media': 1.5, 'Metodo': 'ANOVA Classica (Fisher)', 'xyz': 'libero'}])
        self.assertEqual(righe, [{'Mean': 1.5, 'Method': 'Classical ANOVA (Fisher)', 'xyz': 'libero'}])

    def test_nan_is_missing_without_changing_literal_labels(self):
        data = {'x': [1, 2, 3, float('nan'), None]}
        self.assertIn('x', h.colonne_numeriche(data))
        groups = ['A', 'A', 'B', 'B', float('nan'), None, 'nan', 'nan']
        self.assertEqual(h.colonne_categoriche({'g': groups})['g'],
                         ['A', 'A', 'B', 'B', None, None, 'nan', 'nan'])
        clean, labels, positions = h.casi_completi({'x': list(range(8))}, groups)
        self.assertEqual(positions, [0, 1, 2, 3, 6, 7])
        self.assertEqual(labels, ['A', 'A', 'B', 'B', 'nan', 'nan'])
        self.assertEqual(clean['x'], [0., 1., 2., 3., 6., 7.])

    def test_translation_preserves_user_variable_and_group_labels(self):
        rows = [{'Variabile': 'Media', 'Gruppo': 'media', 'Metodo': 'ANOVA Classica (Fisher)'}]
        self.assertEqual(h.etichette_en(rows),
                         [{'Variable': 'Media', 'Group': 'media', 'Method': 'Classical ANOVA (Fisher)'}])


if __name__ == '__main__':
    unittest.main()
