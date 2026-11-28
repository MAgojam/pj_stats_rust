"""Run with CPython >=3.10, standard library only. PJ_NATIVE_PATH selects a staged build."""
import importlib, json, math, os, pathlib, random, re, statistics, sys, unittest
PROJECT=pathlib.Path(__file__).resolve().parents[1]
ROOT=pathlib.Path(os.environ.get('PJ_MODULE_ROOT',str(PROJECT/'tests/fixtures/pj')))
sys.path.insert(0,os.environ.get('PJ_NATIVE_PATH',str(PROJECT/'dist/python')))
import pj_stats_rust as rust
REF=json.loads(pathlib.Path(__file__).with_name('reference.json').read_text(encoding='utf-8'))

class NativeTests(unittest.TestCase):
    def close(self,a,b,rel=2e-9,absolute=2e-12):
        self.assertTrue(math.isfinite(a) and math.isclose(a,b,rel_tol=rel,abs_tol=absolute),f'{a} != {b}')
    def test_version(self):
        version=re.search(r'^version\s*=\s*"([^"]+)"',(PROJECT/'Cargo.toml').read_text(),re.M).group(1)
        self.assertEqual(rust.__version__,version)
        if 'PJ_MODULE_ROOT' in os.environ:
            self.assertEqual(rust.__version__,json.loads((ROOT/'inst/extdata/mzPj_native_libraries.json').read_text())['libraries'][0]['version'])
    def test_base_R_references(self):
        for record in REF['records']:
            y,x,g=record['y'],record['x'],record['g']
            with self.subTest(groups=len(set(g))):
                d=rust.descrittive_complete(y)
                for key,target in [('media','mean'),('dev_std','sd'),('varianza','var'),('mediana','median')]:self.close(d[key],record['desc'][target])
                self.close(d['ci_95_lower'],record['desc']['ci'][0]); self.close(d['ci_95_upper'],record['desc']['ci'][1])
                pearson=rust.correlazione_pearson(y,x)
                self.close(pearson['r'],record['pearson']['r']); self.close(pearson['p_value'],record['pearson']['p'])
                self.close(pearson['ci_95_lower'],record['pearson']['ci'][0]); self.close(pearson['ci_95_upper'],record['pearson']['ci'][1])
                spearman=rust.correlazione_spearman(y,x)
                self.close(spearman['rho'],record['spearman']['r']); self.close(spearman['p_value'],record['spearman']['p'])
                one=rust.ttest_campione_singolo(y,mu0=.4)
                self.close(one['t_stat'],record['one']['t']); self.close(one['p_value'],record['one']['p'])
                for equal,expected in zip([False,True],record['independent']):
                    t=rust.ttest_indipendente([v for v,label in zip(y,g) if label=='A'],[v for v,label in zip(y,g) if label=='B'],var_uguali=equal)
                    for key,e in [('t_stat',expected['t']),('df',expected['df']),('p_value',expected['p']),('ci_95_lower',expected['ci'][0]),('ci_95_upper',expected['ci'][1])]:self.close(t[key],e)
                paired=rust.ttest_appaiato(y,x)
                self.close(paired['t_stat'],record['paired']['t']);self.close(paired['p_value'],record['paired']['p']);self.close(paired['ci_95_upper'],record['paired']['ci'][1])
                rows=rust.anova_robusta(y,g)
                self.close(rows[0]['Statistica'],record['anova'][0]); self.close(rows[0]['p_value'],record['anova'][1])
                for key,expect in zip(('Statistica','df1','df2','p_value'),record['welch']):self.close(rows[1][key],expect)
                self.close(rows[2]['Statistica'],record['kruskal'][0]); self.close(rows[2]['p_value'],record['kruskal'][1])
                ac=rust.ancova_robusta(y,g,x)
                for row,expect in zip(ac['Effetti'][:2],record['ancova']):self.close(row['F'],expect[0]);self.close(row['p_value'],expect[1])
                for fn,key in [(rust.manova_robusta,'manova'),(lambda Y,g:rust.mancova_robusta(Y,g,x),'mancova')]:
                    for row,expect in zip(fn(record['Y'],g),record[key]):
                        for col,e in zip(('Valore','F_Approx','df1','df2','p_value'),expect):self.close(row[col],e)
                ols=rust.regressione_lineare(x,y)
                self.close(ols['intercetta'],record['ols']['b'][0]);self.close(ols['pendenza'],record['ols']['b'][1])
                self.close(ols['p_pendenza'],record['ols']['p'][1]);self.close(ols['se_pendenza'],record['ols']['se'][1]);self.close(ols['r2'],record['ols']['r2'])
    def test_small_df_mean_intervals(self):
        # 95% mean intervals depend on qt(.975,df), not a large-df approximation.
        critical={1:12.706204736174705,2:4.302652729749464,3:3.18244630528371,5:2.5705818356363155,10:2.2281388519862747}
        for df,t in critical.items():
            values=list(map(float,range(df+1))); d=rust.descrittive_complete(values)
            self.close((d['ci_95_upper']-d['media'])/d['errore_std'],t)
    def test_correlations_edges_and_missing(self):
        for y in [[1.,2.,3.,4.],[-1.,-2.,-3.,-4.]]:
            r=rust.correlazione_pearson([1.,2.,3.,4.],y)
            for key in ('r','p_value','ci_95_lower','ci_95_upper'):self.assertTrue(math.isfinite(r[key]))
            self.close(abs(r['r']),1.);self.assertEqual(r['p_value'],0.)
        r=rust.correlazione_pearson([1,2,4],[2,4,3]); self.assertEqual([r['ci_95_lower'],r['ci_95_upper']],[-1.,1.])
        rows=rust.matrice_correlazione({'x':[1,math.nan,3,4,5,6],'y':[2,9,math.nan,9,10,13]})
        self.assertEqual(rows[0]['n'],4);self.close(rows[0]['Correlazione'],.9944903161976938)
        r=rust.correlazione_pearson([1e200,2e200,3e200,4e200],[4e200,1e200,3e200,2e200]);self.close(r['r'],-.4)
    def test_large_offset_correlations(self):
        x=[1,2,3,4,6]; y=[3,2,4,7,6]
        baseline=rust.correlazione_pearson(x,y)
        shifted=rust.correlazione_pearson([v+1e14 for v in x],[v+1e14 for v in y])
        self.close(baseline['r'],shifted['r'])
    def test_input_validation(self):
        invalid=[lambda:rust.bootstrap_media([1,2,3],n_reps=0),lambda:rust.bootstrap_media([1,2,3],n_reps=1),lambda:rust.bootstrap_media([1,2,3],alpha=0),lambda:rust.bootstrap_media([1,2,3],alpha=math.nan),lambda:rust.quantili([],prob=[.5]),lambda:rust.quantili([1,2],prob=[1.1]),lambda:rust.quantili([1,2],prob=[math.nan]),lambda:rust.matrice_correlazione({'x':[1,2,3],'y':[1,2]}),lambda:rust.matrice_correlazione({'x':[1,2,3]},metodo='typo'),lambda:rust.correlazione_pearson([1,2,math.nan],[1,2,3]),lambda:rust.correlazione_spearman([1,2,math.nan],[1,2,3]),lambda:rust.descrittive_complete([1,math.inf]),lambda:rust.ttest_campione_singolo([2,2,2]),lambda:rust.ttest_indipendente([1,1],[2,2]),lambda:rust.ttest_appaiato([1,2,3],[0,1,2]),lambda:rust.regressione_lineare([1,math.nan,3],[2,3,4]),lambda:rust.mancova_robusta({'a':[1,2],'b':[1]},['A','A'],[1,2]),lambda:rust.manova_robusta({'a':[1,2,3,4,5],'b':[2,1,4,3,6]},['A','A','B','B','C'])]
        for fn in invalid:
            with self.subTest(fn=fn):
                with self.assertRaises(ValueError): fn()
    def test_undefined_inference(self):
        with self.assertRaises(ValueError):rust.regressione_lineare([1,2,3,4],[2,4,6,8])
        with self.assertRaises(ValueError):rust.regressione_lineare([1,2,3,4],[2,2,2,2])
        d=rust.descrittive_complete([2,2,2,2]);self.assertIsNone(d['skewness']);self.assertIsNone(d['kurtosis'])
        d=rust.descrittive_complete([1,2]);self.assertIsNone(d['skewness']);self.assertIsNone(d['kurtosis'])
    def test_multiple_testing_R(self):
        for method,expected in REF['adjust'].items():
            result=rust.correggi_p(REF['p_values'],method)
            for a,b in zip(result,expected):
                if b is None:self.assertIsNone(a)
                else:self.close(a,b)
        self.assertEqual(rust.correggi_p([]),[])
        with self.assertRaises(ValueError):rust.correggi_p([-.01])
    def test_contingency_R(self):
        result=rust.contingenza(REF['counts']['table'])
        self.close(result['chi2'],REF['counts']['chi2']);self.close(result['p_value'],REF['counts']['p'])

        for arow,brow in zip(result['expected'],REF['counts']['expected']):
            for a,b in zip(arow,brow):self.close(a,b)
        for table in [[[0,0],[1,2]],[[1,-1],[2,3]],[[1,2],[3]],[[.5,1],[2,3]]]:
            with self.assertRaises(ValueError):rust.contingenza(table)
    def test_mann_whitney_ties_R(self):
        m=REF['mann'];result=rust.mann_whitney_u(m['x'],m['y']);self.close(result['p_value'],m['p'])
        with self.assertRaises(ValueError):rust.mann_whitney_u([1,1],[1,1])
    def test_row_statistics_preserve_positions(self):
        columns=[[1,None,3,math.nan],[3,4,None,None]]
        self.assertEqual(rust.statistiche_righe(columns),[2.,4.,3.,None])
        self.assertEqual(rust.statistiche_righe(columns,min_validi=2),[2.,None,None,None])
        self.assertEqual(rust.statistiche_righe(columns,'n_validi'),[2.,1.,1.,0.])
        self.close(rust.statistiche_righe(columns,'dev_std')[0],math.sqrt(2))
        with self.assertRaises(ValueError):rust.statistiche_righe([[1],[1,2]])
        self.assertEqual(rust.calcola_somma([1e16,1.,-1e16]),1.)
    def test_bootstrap_seed_constant_and_oracle(self):
        x=[1.,2.,3.,4.,5.]
        a=rust.bootstrap_media(x,n_reps=20000,seed=42)
        self.assertEqual(a,rust.bootstrap_media(x,n_reps=20000,seed=42))
        self.assertNotEqual(a['media_bootstrap'],rust.bootstrap_media(x,n_reps=20000,seed=43)['media_bootstrap'])
        self.assertLess(abs(a['media_bootstrap']-statistics.mean(x)),.025)
        self.assertLess(abs(a['se_bootstrap']-math.sqrt(statistics.pvariance(x)/len(x))),.015)
        for stat in ['media','mediana']:
            r=rust.bootstrap_statistica([7.]*8,stat,n_reps=100,seed=0)
            self.assertEqual((r['stima_originale'],r['ci_lower'],r['ci_upper'],r['se_bootstrap']),(7.,7.,7.,0.))
        # Median example with an outlier: useful robust alternative to mean.
        r=rust.bootstrap_statistica([1.,2.,3.,4.,100.],'mediana',n_reps=1000,seed=5)
        self.assertEqual(r['stima_originale'],3.)
    def test_multivariate_units_and_singletons(self):
        record=REF['records'][1]; Y=record['Y']; groups=record['g']; x=record['x']
        scaled={name:[v*1e-8 for v in values] for name,values in Y.items()}
        for fn in [lambda a:rust.manova_robusta(a,groups),lambda a:rust.mancova_robusta(a,groups,x)]:
            for original,changed in zip(fn(Y),fn(scaled)):
                self.close(original['p_value'],changed['p_value']);self.close(original['Valore'],changed['Valore'])
        with self.assertRaises(ValueError):rust.ancova_robusta([1,2,3,4,5],['A','A','B','B','C'],[1,2,1,3,5])
        with self.assertRaises(ValueError):rust.anova_robusta([1,2,3,4,5],['A','A','B','B','C'])
    def test_strong_multivariate_signal(self):
        rng=random.Random(16);groups=[];a=[];b=[]
        for i,(mx,my) in enumerate([(1e7,0.),(-1e7,0.),(0.,1e7)]):
            for _ in range(12):
                groups.append(str(i));a.append(mx+rng.uniform(-1,1));b.append(my+rng.uniform(-1,1))
        for row in rust.manova_robusta({'a':a,'b':b},groups):
            self.assertGreater(row['F_Approx'],1e12);self.assertLess(row['p_value'],1e-8)
    def test_script71_data_and_partial_fallback(self):
        record=REF['records'][1]
        for data in [dict(record['Y'],Group=record['g']),{'Group':['A','A','B','B']}]:
            captures=[]
            ns={'data':data,'mzpjShowTable':lambda *a,**k:captures.append(k['name']),'mzpjListLibraries':lambda:[],'mzpjShowChart':lambda *a,**k:None,'mzpjShowText':lambda *a,**k:None}
            exec(compile((ROOT/'pjscript/71_rust_stats_descriptives.py').read_text(encoding='utf-8'),'script71','exec'),ns)
            self.assertEqual(len(captures),13)
    def test_script72(self):
        names=[]
        exec(compile((ROOT/'pjscript/72_rust_batch_inference.py').read_text(encoding='utf-8'),'script72','exec'),{'mzpjShowTable':lambda *a,**k:names.append(k['name']),'mzpjShowChart':lambda *a,**k:None})
        self.assertEqual(len(names),6)
    def test_script71_fallback(self):
        captures=[]
        def table(*args,**kwargs):captures.append((args,kwargs))
        namespace={'data':{},'mzpjShowTable':table,'mzpjListLibraries':lambda:[],'mzpjShowChart':lambda *a,**k:None,'mzpjShowText':lambda *a,**k:None}
        exec(compile((ROOT/'pjscript/71_rust_stats_descriptives.py').read_text(encoding='utf-8'),'script71','exec'),namespace)
        self.assertEqual(len(captures),13) # twelve statistical outputs plus library catalog

if __name__=='__main__':unittest.main(verbosity=2)
