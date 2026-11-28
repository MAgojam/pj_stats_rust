"""Independent R oracle for the 1.2 extensions, invalid inputs and thread equivalence."""
import json, math, os, pathlib, sys, unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,os.environ.get('PJ_NATIVE_PATH',str(ROOT/'dist/python')))
import pj_stats_rust as s
REF=json.loads((ROOT/'tests/reference_extensions.json').read_text(encoding='utf-8'))
RANGE=json.loads((ROOT/'tests/reference_range_scipy.json').read_text(encoding='utf-8'))

class Extensions(unittest.TestCase):
    def close(self,a,b,tol=2e-8):
        self.assertTrue(math.isfinite(a) and abs(a-b)<=tol*max(1,abs(b)),f'{a} != {b}')
    def test_studentized_range_cdf(self):
        for z in RANGE['ranges']:
            with self.subTest(**z):
                df=math.inf if z['df']=='inf' else z['df']
                self.close(s.range_studentizzato_cdf(z['q'],z['k'],df),z['p'],tol=3e-8)
    def test_studentized_range_quantiles(self):
        for z in REF['quantiles']:
            df=math.inf if z['df']=='inf' else z['df']
            q=s.range_studentizzato_quantile(z['p'],z['k'],df)
            # R documents qtukey accuracy at four decimal places.
            self.close(q,z['q'],tol=3e-5)
            self.close(s.range_studentizzato_cdf(q,z['k'],df),z['p'],tol=2e-10)
    def test_tukey_and_games_howell(self):
        for f,key in [(s.tukey_hsd,'tukey'),(s.games_howell,'gh')]:
            results=f(REF['groups'])
            for row,z in zip(results,REF['posthoc']):
                ref=z[key]
                for a,b in [(row['diff_medie'],ref['diff']),(row['p_value'],ref['p']),
                            (row['ci_lower'],ref['ci'][0]),(row['ci_upper'],ref['ci'][1])]:
                    self.close(a,b,tol=4e-5)
                if key=='gh':self.close(row['df'],ref['df'])
    def test_power_against_base_R(self):
        for z in REF['powers']:
            self.close(s.potenza_t(z['n'],z['d'],tipo=z['kind']),z['p'],tol=2e-7)
        for z in REF['anova']:
            self.close(s.potenza_anova(int(z['k']),z['n'],z['f']),z['p'],tol=2e-7)
        self.close(s.potenza_t(25,.6,alternativa='greater'),s.potenza_t(25,-.6,alternativa='less'))
        self.assertLess(s.potenza_t(25,-.6,alternativa='greater'),.05)
    def test_integer_sample_sizes(self):
        for kind in ('indipendenti','appaiato','singolo'):
            r=s.numerosita_t(.5,tipo=kind)
            self.assertGreaterEqual(r['potenza'],.8)
            self.assertLess(s.potenza_t(r['n_per_group']-1,.5,tipo=kind),.8)
        r=s.numerosita_anova(4,.25)
        self.assertGreaterEqual(r['potenza'],.8)
        self.assertLess(s.potenza_anova(4,r['n_per_group']-1,.25),.8)
    def test_batch_missing_errors_adjustment_and_parallelism(self):
        for z in REF['batch']:
            args=(REF['columns'],REF['groups_batch'],'A','B')
            single=s.ttest_colonne(*args,var_uguali=z['pooled'],n_thread=1)
            self.assertEqual(single,s.ttest_colonne(*args,var_uguali=z['pooled'],n_thread=3))
            for row,ref in zip(single,z['rows']):
                self.assertEqual(row['Variabile'],ref['name'])
                for a,b in [(row['t_stat'],ref['t']),(row['df'],ref['df']),(row['p_value'],ref['p']),
                            (row['p_corretto'],ref['adjusted']),(row['ci_lower'],ref['ci'][0]),(row['ci_upper'],ref['ci'][1])]:self.close(a,b)
            self.assertIsNone(single[2]['p_value']);self.assertIsNotNone(single[2]['error'])
            self.assertIsNone(single[3]['p_corretto'])
    def test_extra_descriptives_and_binomial_median_CI(self):
        for z in REF['extra']:
            x=z['x'] if isinstance(z['x'],list) else [z['x']]
            r=s.descrittive_extra(x)
            for key,value in [('media_troncata',z['trimmed']),('media_winsorizzata',z['winsor']),('mediana',z['median']),('ci_coverage',z['coverage'])]:self.close(r[key],value,tol=2e-12)
            self.assertEqual(r['ci_rank'],z['rank'])
            if z['ci'] is not None:
                self.close(r['ci_lower'],z['ci'][0]);self.close(r['ci_upper'],z['ci'][1])
            else:self.assertIsNone(r['ci_lower']);self.assertFalse(r['ci_bounded'])
        self.assertEqual(s.descrittive_extra([1,1,2,2,3])['mode'],[1,2])
        self.assertEqual(s.descrittive_extra([1,2,3])['mode'],[])
    def test_legacy_rank_tests_explicit_asymptotic_reference(self):
        for z in REF['legacy']:
            r=s.mann_whitney_u(z['a'],z['b'])
            self.close(r['p_value'],z['mann_p'])
            self.close(r['u1'],z['mann_u'])
        for z in REF['spearman']:
            r=s.correlazione_spearman(z['x'],z['y'])
            self.close(r['rho'],z['r']);self.close(r['p_value'],z['p'])
    def test_invalid_inputs(self):
        calls=[lambda:s.descrittive_extra([]),lambda:s.descrittive_extra([1,2],trim=.5),
               lambda:s.potenza_t(1,.5),lambda:s.potenza_t(10,.5,tipo='welch'),
               lambda:s.numerosita_t(0),lambda:s.tukey_hsd([[1,1],[1,1]]),
               lambda:s.games_howell([[1,1],[2,3]]),lambda:s.range_studentizzato_cdf(2,1,10),
               lambda:s.range_studentizzato_quantile(1.1,3,10),
               lambda:s.ttest_colonne({'x':[1,2]},['A'],'A','B')]
        for call in calls:
            with self.assertRaises(ValueError):call()

if __name__=='__main__':unittest.main()
