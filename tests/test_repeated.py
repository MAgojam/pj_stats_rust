"""Repeated-measures contracts and independent base R fixtures; standard library only."""
import copy,json,math,os,pathlib,sys,unittest
PROJECT=pathlib.Path(__file__).resolve().parents[1]
ROOT=pathlib.Path(os.environ.get('PJ_MODULE_ROOT',str(PROJECT/'tests/fixtures/pj')))
sys.path.insert(0,os.environ.get('PJ_NATIVE_PATH',str(PROJECT/'dist/python')))
import pj_stats_rust as rust
REF=json.loads(pathlib.Path(__file__).with_name('reference_repeated.json').read_text(encoding='utf-8'))
class RepeatedTests(unittest.TestCase):
    comparisons=0
    def close(self,a,b):
        self.assertIsNotNone(a)
        self.assertTrue(math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-10),f'{a} != {b}')
        type(self).comparisons+=1
    def run_case(self,c):
        model=c['model'];kw={'misure':c['misure'] if 'manova' in model or 'mancova' in model else c['misure']['Outcome'],'gruppi':c['gruppi']}
        if 'ancova' in model:kw['covariate']=c['covariate']
        return getattr(rust,model)(**kw)
    def test_independent_R_24_designs(self):
        for c in REF['cases']:
            with self.subTest(model=c['model'],groups=bool(c['gruppi']),times=len(next(iter(c['misure'].values())))):
                actual=self.run_case(c);self.assertEqual(actual['included_rows'],c['included_rows']);self.assertEqual(actual['n_subjects'],c['n_subjects'])
                for section in ['univariate','multivariate']:
                    keys=['Outcome','Effect','Stratum'] if section=='univariate' else ['Effect','Stratum','Statistic']
                    mapping={tuple(v[k]for k in keys):v for v in actual[section]}
                    self.assertEqual(len(mapping),len(c[section]))
                    for row in c[section]:
                        got=mapping[tuple(row[k]for k in keys)]
                        for key in ['F','df1','df2','p_value','p_GG','p_HF','Value']:
                            if key in row:self.close(got[key],row[key])
                sph={v['Outcome']:v for v in actual['sphericity']}
                for name,expected in c['sphericity'].items():
                    for key,dest in [('epsilon_GG','epsilon_GG'),('epsilon_HF','epsilon_HF'),('W','Mauchly_W'),('p','p_value')]:
                        if expected[key]is not None:self.close(sph[name][dest],expected[key])
                for name,value in (c['refs'].items() if isinstance(c['refs'],dict)else[]):self.close(actual['covariate_reference'][name],value)
    def test_script73(self):
        tables=[];plots=[];images=[]
        namespace={'mzpjShowTable':lambda *a,**k:tables.append((a,k)), 'mzpjShowText':lambda *a,**k:None,'mzpjShowLine':lambda *a,**k:plots.append((a,k)),
                   'mzpjResourcePath':lambda name:str(ROOT/'inst/extdata'/name),
                   'mzpjShowImage':lambda data,**k:images.append((data.read(),k))}
        exec(compile((ROOT/'pjscript/73_rust_repeated_measures.py').read_text(encoding='utf-8-sig'),'script73','exec'),namespace)
        self.assertEqual(len(tables),17);self.assertEqual(len(plots),2)
        self.assertTrue(all(options['result_type']=='image' for _,options in plots))
        self.assertEqual(len(images),1);self.assertTrue(images[0][0].startswith(b'\x89PNG\r\n\x1a\n'))
        self.assertTrue(all(r['n_subjects']==44 for r in namespace['reports']))
    def test_two_times_matches_paired_t_squared(self):
        a=[1.,3.,2.,5.,4.,7.];b=[3.,4.,4.,7.,5.,6.]
        report=rust.rm_anova([a,b]);row=report['univariate'][0]
        self.close(row['F'],rust.ttest_appaiato(a,b)['t_stat']**2)
        self.assertEqual(row['df1'],1.);self.assertEqual(report['sphericity'][0]['epsilon_GG'],1.)
    def test_missing_listwise_and_raise(self):
        measures=[[1.,2.,3.,4.,5.],[2.,None,4.,6.,7.],[3.,5.,5.,7.,8.]]
        report=rust.rm_anova(measures)
        self.assertEqual(report['included_rows'],[0,2,3,4]);self.assertEqual(report['n_excluded'],1)
        with self.assertRaises(ValueError):rust.rm_anova(measures,missing='raise')
        dirty=copy.deepcopy(measures);dirty[0][0]=math.inf
        with self.assertRaises(ValueError):rust.rm_anova(dirty)
    def test_invalid_designs(self):
        m=[[1.,2.,3.,4.,5.,6.],[2.,4.,3.,6.,8.,7.],[3.,3.,4.,8.,7.,10.]]
        calls=[lambda:rust.rm_anova([m[0]]),lambda:rust.rm_anova([m[0],m[1][:-1]]),lambda:rust.rm_anova(m,gruppi=['A']*6),lambda:rust.rm_anova(m,gruppi=['A','A','A','A','A','B']),lambda:rust.rm_ancova(m,{}),lambda:rust.rm_ancova(m,{'age':[1.]*6}),lambda:rust.rm_ancova(m,{'a':m[0],'duplicate':m[0]}),lambda:rust.rm_manova({'one':m}),lambda:rust.rm_manova({'one':m,'two':m[:2]}),lambda:rust.rm_mancova({'one':m,'two':m},{'age':[1.,2.]}),lambda:rust.rm_anova(m,livelli=['T1','T1','T3']),lambda:rust.rm_anova(m,missing='impute')]
        for fn in calls:
            with self.subTest(fn=fn):
                with self.assertRaises(ValueError):fn()
    def test_singular_multivariate_preserves_univariate(self):
        a=[1.,2.,4.,5.,7.,8.,10.,12.];m=[a,[v+(i%3) for i,v in enumerate(a)],[v+(i%4)*2 for i,v in enumerate(a)]]
        result=rust.rm_manova({'a':m,'duplicate':m})
        self.assertTrue(all(row['p_value']is None for row in result['multivariate']))
        self.assertTrue(all(row['p_value']is not None for row in result['univariate']))
    def test_order_and_units_invariance(self):
        c=copy.deepcopy(REF['cases'][-1]);a=self.run_case(c)
        for values in c['misure'].values():values.reverse()
        b=self.run_case(c)
        for x,y in zip(a['univariate'],b['univariate']):self.close(x['F'],y['F']);self.close(x['p_GG'],y['p_GG']) if x['Stratum']=='within'else None
        for x,y in zip(a['multivariate'],b['multivariate']):self.close(x['Value'],y['Value'])
        c=copy.deepcopy(REF['cases'][-1]);name=next(iter(c['misure']))
        c['misure'][name]=[[None if v is None else v*1e-5 for v in column]for column in c['misure'][name]]
        b=self.run_case(c)
        for x,y in zip(a['multivariate'],b['multivariate']):self.close(x['Value'],y['Value'])
if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False)
    print('Numerical comparisons:',RepeatedTests.comparisons)
    sys.exit(not result.result.wasSuccessful())
