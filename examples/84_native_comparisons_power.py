# Pj/Pjp, pj_stats_rust >= 1.2.0; Embedded or System Python.
# SYNTHETIC data. No Service file or optional Python statistical package.
# Change these planning assumptions deliberately; power is prospective, not
# "observed power" calculated from a fitted p-value.
import pj_stats_rust as rust
if tuple(map(int,rust.__version__.split('.')[:2])) < (1,2):
    raise RuntimeError('This script requires pj_stats_rust >= 1.2.0.')
groups=[[1.2,2,3.1,4.5,5],[3,3.4,4,5.5,6.1,7],[1,2,4,8,11,14,15],[-1,.5,1,2]]
labels=['Group A','Group B','Group C','Group D']
mzpjShowText('**Comparisons and sample-size planning.** Tukey–Kramer assumes a common within-group variance; '
             'Games–Howell uses unequal-variance pairwise inference. Their family-adjusted p-values need no extra Holm correction.')
mzpjShowTable(rust.tukey_hsd(groups,labels=labels),name='native12_tukey',title='Tukey-Kramer HSD: all pairs')
mzpjShowTable(rust.games_howell(groups,labels=labels),name='native12_gh',title='Games-Howell: all pairs')
columns={'Outcome 1':[1,4,3,7,2,None,8,9,5,10],
         'Outcome 2':[8,9,11,7,6,12,4,3,5,2],
         'Constant (intentionally invalid)':[1]*10}
mzpjShowTable(rust.ttest_colonne(columns,['A']*5+['B']*5,'A','B',n_thread=2),
              name='native12_batch_t',title='Many columns: Welch tests and Holm correction',
              notes='Missing values are removed separately per column. An invalid column keeps its own error row and is excluded from multiplicity. Confidence intervals are unadjusted.')
extra=rust.descrittive_extra(groups[2],trim=.2)
extra['mode']=', '.join(map(str,extra['mode'])) or 'No unique empirical mode'
mzpjShowTable([extra],name='native12_robust',title='Trimmed/Winsorized means and median confidence interval',
              notes='Trimming removes floor(n*trim) observations per tail. Median CI uses exact binomial order statistics; coverage is discrete. Modes are returned below separately.')
effect=.5; target=.8
plan=rust.numerosita_t(effect,potenza=target)
mzpjShowTable([{'Design':'Independent equal-size groups, common SD','Standardized effect':effect,**plan},
               {'Design':'Paired differences (SD of differences)','Standardized effect':effect,**rust.numerosita_t(effect,potenza=target,tipo='appaiato')}],
              name='native12_power_plan',title='Minimum integer sample size for target power',
              notes='For independent groups, n is per group; for paired data, n means complete pairs. Two-sided alpha=.05, both rejection tails included. No attrition inflation is applied.')
profile={'N':[],'Power':[],'Effect':[]}
for d in (.2,.5,.8):
    for n in (5,10,15,20,30,40,60,80,120,160):
        profile['N'].append(n);profile['Power'].append(rust.potenza_t(n,d));profile['Effect'].append('d = '+str(d))
mzpjShowPlotlyLine(profile,'N','Power',group='Effect',sort_x=True,name='native12_power_curves',
                  title='Prospective t-test power by per-group sample size',height=440,result_type='html')
print('84_native_comparisons_power: completed with native version',rust.__version__)
