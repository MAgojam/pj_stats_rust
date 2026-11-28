"""Independent exact enumerations, effect identities and reproducible resampling."""
import itertools, math, os, pathlib, statistics, sys, unittest
PROJECT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,os.environ.get('PJ_NATIVE_PATH',str(PROJECT/'dist/python')))
import pj_stats_rust as rust

def correlation(x,y):
    a,b=statistics.mean(x),statistics.mean(y)
    return sum((u-a)*(v-b) for u,v in zip(x,y))/math.sqrt(sum((u-a)**2 for u in x)*sum((v-b)**2 for v in y))


class EffectsResampling(unittest.TestCase):
    def test_independent_permutation_exact(self):
        a,b=[1.,2.,5.],[2.,6.,7.]
        values=a+b; observed=statistics.mean(a)-statistics.mean(b)
        distribution=[]
        for indices in itertools.combinations(range(len(values)),len(a)):
            selected=set(indices)
            distribution.append(statistics.mean(values[i] for i in selected)-statistics.mean(values[i] for i in range(len(values)) if i not in selected))
        expected=sum(abs(x)>=abs(observed)-1e-12 for x in distribution)/len(distribution)
        r=rust.test_permutazione(a,b,esatto=True)
        self.assertTrue(r['exact']);self.assertEqual(r['n_perm'],len(distribution))
        self.assertAlmostEqual(r['p_value'],expected,places=14)

    def test_paired_and_correlation_exact(self):
        a,b=[1.,4.,5.,8.],[0.,2.,4.,5.]
        diff=[x-y for x,y in zip(a,b)]; observed=statistics.mean(diff)
        distribution=[statistics.mean(d*s for d,s in zip(diff,signs)) for signs in itertools.product((-1.,1.),repeat=len(diff))]
        r=rust.test_permutazione_appaiato(a,b,esatto=True)
        self.assertAlmostEqual(r['p_value'],sum(abs(x)>=abs(observed)-1e-12 for x in distribution)/len(distribution),places=14)
        x,y=[1.,2.,3.,4.],[2.,1.,4.,3.]
        observed=correlation(x,y); distribution=[correlation(x,p) for p in itertools.permutations(y)]
        r=rust.test_permutazione_correlazione(x,y,esatto=True)
        self.assertAlmostEqual(r['p_value'],sum(abs(v)>=abs(observed)-1e-12 for v in distribution)/len(distribution),places=14)

    def test_cliff_and_rank_biserial(self):
        a,b=[1.,2.,2.,4.,6.],[2.,3.,5.,7.]
        expected=sum((x>y)-(x<y) for x in a for y in b)/(len(a)*len(b))
        for r,key in [(rust.cliff_delta(a,b),'delta'),(rust.rank_biserial(a,b),'r_rb')]:
            self.assertAlmostEqual(r[key],expected,places=14)
            self.assertLessEqual(-1,r['ci_lower']);self.assertLessEqual(r['ci_lower'],r[key]);self.assertLessEqual(r[key],r['ci_upper']);self.assertLessEqual(r['ci_upper'],1)
        paired=rust.rank_biserial_appaiato([1.,4.,5.,8.],[0.,2.,4.,5.])
        self.assertEqual(paired['r_rb'],1.)

    def test_threads_and_seed(self):
        x=[.1,.3,.5,1.,1.5,2.,3.,4.];y=[.2,.8,.6,1.2,2.,1.8,2.8,4.4]
        for function,args,kwargs in [(rust.test_permutazione,(x,y),dict(n_perm=500,esatto=False)),
                                     (rust.test_permutazione_appaiato,(x,y),dict(n_perm=500,esatto=False)),
                                     (rust.test_permutazione_correlazione,(x,y),dict(n_perm=500,esatto=False)),
                                     (rust.bootstrap_confronto,(x,y),dict(n_reps=500)),
                                     (rust.bootstrap_correlazione,(x,y),dict(n_reps=500))]:
            one=function(*args,seed=42,n_thread=1,**kwargs)
            two=function(*args,seed=42,n_thread=2,**kwargs)
            for key in ('statistic','p_value','stima_originale','stima_bootstrap','ci_lower','ci_upper'):
                if key in one:self.assertEqual(one[key],two[key],(function.__name__,key))

    def test_paired_hedges_and_validation(self):
        a,b=[1.,4.,5.,8.,9.],[0.,2.,4.,5.,7.]
        d=[x-y for x,y in zip(a,b)]
        r=rust.effetto_hedges_appaiato(a,b)
        self.assertAlmostEqual(r['cohen_dz'],statistics.mean(d)/statistics.stdev(d),places=13)
        for function,args in [(rust.effetto_hedges,([1.],[2.,3.])),(rust.test_permutazione,([1.,math.nan],[2.,3.])),(rust.nct_cdf,(1.,0.,0.)),(rust.ncf_cdf,(1.,2.,3.,-1.))]:
            with self.assertRaises(ValueError):function(*args)


if __name__=='__main__': unittest.main()
