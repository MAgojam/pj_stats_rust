# Pj/Pjp: native pj_stats_rust >= 1.2.0, Embedded or System Python.
# SYNTHETIC values; deterministic seed. No optional Python package or dataset required.
import time
import pj_stats_rust as rust
if tuple(map(int,rust.__version__.split('.')[:2])) < (1,2):
    raise RuntimeError('This script requires pj_stats_rust >= 1.2.0.')
REPS = 5000
THREADS = 2
a = [5.1,4.9,6.2,7.0,5.8,6.1,8.3,7.2,5.7,6.9,7.5,8.1]
b = [3.9,4.2,5.6,4.8,5.2,4.1,6.0,5.4,6.3,4.4,5.9]
mzpjShowText('**Resampling and effect sizes.** Exact enumeration is distinguished from Monte Carlo. '
             'Intervals concern the named statistic; bootstrap and noncentral-t intervals use different assumptions.')
start=time.perf_counter()
boot=rust.bootstrap_confronto(a,b,n_reps=REPS,seed=83,metodo='bca',n_thread=THREADS)
elapsed=time.perf_counter()-start
mzpjShowTable([boot],name='native12_boot_compare',title='BCa bootstrap: difference of means')
mc=rust.test_permutazione(a,b,n_perm=REPS,seed=83,n_thread=THREADS,esatto=False)
exact=rust.test_permutazione(a[:4],b[:4],esatto=True)
mzpjShowTable([{'Method':'Monte Carlo, full sample',**mc},
               {'Method':'Exact, first four per group',**exact}],
              name='native12_permutation',title='Permutation tests for independent samples',
              notes='The exact and Monte Carlo rows use different sample sizes. Monte Carlo uses the (b+1)/(B+1) correction; p_se describes simulation error.')
effects=[{'Effect':'Hedges g',**rust.effetto_hedges(a,b)},
         {'Effect':"Cliff delta",**rust.cliff_delta(a,b)},
         {'Effect':'Rank-biserial',**rust.rank_biserial(a,b)}]
effect_rows=[]
for e in effects:
    effect_rows.append({key:value for key,value in e.items()
                        if isinstance(value,(int,float,str,bool)) or value is None})
mzpjShowTable(effect_rows,name='native12_effects',title='Standardized and rank-based effects',
              notes='Hedges g uses a noncentral-t CI under a common-variance normal model; rank-based CIs use their documented asymptotic method.')
before=[9.2,8.4,7.8,10.1,8.9,11.2,7.5,9.8]
after=[8.1,8.7,6.5,8.9,8.0,9.7,7.1,8.0]
paired=rust.test_permutazione_appaiato(before,after,esatto=True)
mzpjShowTable([paired],name='native12_paired_perm',title='Exact paired sign-flip test (before minus after)')
mzpjShowTable([rust.effetto_hedges_appaiato(before,after)],name='native12_paired_effect',title='Paired Hedges gz')
one=rust.bootstrap_ci(a,n_reps=REPS,seed=83,n_thread=1)
many=rust.bootstrap_ci(a,n_reps=REPS,seed=83,n_thread=THREADS)
same=all(one[k]==many[k] for k in ('stima_originale','ci_lower','ci_upper','se_bootstrap'))
assert same
mzpjShowTable([{'Replicates':REPS,'Requested threads':THREADS,'Elapsed seconds (this PC)':elapsed,
                'Same seed: identical estimates with 1 and 2 threads':same}],
              name='native12_reproducibility',title='Reproducibility and local timing',
              notes='One measurement on this computer, not a comparison with another implementation. The historical bootstrap_media/bootstrap_statistica generators remain unchanged.')
print('83_native_resampling_effects: completed; deterministic thread check PASSED')
