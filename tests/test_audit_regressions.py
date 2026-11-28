"""Base R numeric references and regressions found during the 2026-11-28 audit."""
import json, math, os, pathlib, sys, unittest
PROJECT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,os.environ.get('PJ_NATIVE_PATH',str(PROJECT/'dist/python')))
import pj_stats_rust as rust
REF=json.loads((PROJECT/'tests/reference_audit.json').read_text(encoding='utf-8'))


class AuditRegressions(unittest.TestCase):
    def close(self,actual,expected,rel=2e-7,absolute=2e-8):
        self.assertTrue(math.isfinite(actual) and math.isclose(actual,expected,rel_tol=rel,abs_tol=absolute),f'{actual} != {expected}')

    def test_noncentral_distributions_against_base_R(self):
        for z in REF['t']:
            with self.subTest(distribution='t',**z):
                self.close(rust.nct_cdf(z['x'],z['df'],z['ncp']),z['value'])
        for z in REF['f']:
            with self.subTest(distribution='F',**z):
                self.close(rust.ncf_cdf(z['x'],z['df1'],z['df2'],z['ncp']),z['value'])

    def test_fisher_large_margins(self):
        for z in REF['fisher']:
            with self.subTest(table=z['table']):
                r=rust.fisher_esatto(z['table'])
                self.close(r['p_value'],z['p'],rel=1e-9,absolute=1e-12)

    def test_hedges_and_noncentral_confidence_limits(self):
        for z in REF['effects']:
            r=rust.effetto_hedges(z['a'],z['b'])
            for key,target in [('cohen_d',z['d']),('hedges_g',z['g']),('ci_lower',z['ci'][0]),('ci_upper',z['ci'][1])]:
                self.close(r[key],target,rel=1e-8,absolute=1e-9)

    def test_kendall_invariant_to_extreme_positive_scaling(self):
        x,y=[1.,2.,3.,4.],[2.,1.,4.,3.]
        base=rust.kendall_tau(x,y)
        for scale in (1e-200,1e200):
            r=rust.kendall_tau([v*scale for v in x],[v*scale for v in y])
            for key in ('tau','p_value','concordant','discordant'):
                self.assertEqual(r[key],base[key])

    def test_full_precision_returned(self):
        value=rust.calcola_media([1.,0.,0.,0.,0.,0.,0.])
        self.assertAlmostEqual(value,1/7,places=15)
        self.assertNotEqual(value,round(value,4))
        r=rust.correlazione_pearson([1.,3.,4.,7.,9.],[2.,1.,5.,6.,10.])
        self.assertNotEqual(r['r'],round(r['r'],4))

    def test_shapiro_against_base_R(self):
        for z in REF['shapiro']:
            r=rust.shapiro_wilk(z['x'])
            self.close(r['statistic'],z['w'],rel=1e-6,absolute=1e-8)
            self.close(r['p_value'],z['p'],rel=2e-5,absolute=1e-8)

    def test_multiple_regression_and_HC3_against_base_R(self):
        for z in REF['regression']:
            r=rust.regressione_multipla(z['y'],z['x'],diagnostica=True)
            for i,row in enumerate(r['coefficients']):
                for key,values in [('estimate',z['beta']),('se',z['se']),('se_hc3',z['hc3'])]:
                    self.close(row[key],values[i],rel=1e-9,absolute=1e-11)
            for actual,target in zip(r['leverage'],z['hat']):self.close(actual,target,rel=1e-9,absolute=1e-11)


if __name__=='__main__': unittest.main()
