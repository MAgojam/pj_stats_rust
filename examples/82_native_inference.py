# Pj/Pjp: pj_stats_rust >= 1.2.0. Self-contained SYNTHETIC teaching data.
# Run unchanged with Embedded and System Python. No Service file, NumPy or SciPy.
# No data/dataext writes. For real data, replace the aligned vectors below and
# remove missing rows jointly across y and its predictors before regression.
import math
import random
import pj_stats_rust as rust
if tuple(map(int, rust.__version__.split('.')[:2])) < (1, 2):
    raise RuntimeError('This script requires Pj with pj_stats_rust >= 1.2.0.')
mzpjShowText('**Native inference, synthetic observations.** All calculations below use Rust; '
             'the tables retain raw numerical values and only their display is formatted.')
mzpjShowTable([{'Library': 'pj_stats_rust', 'Version': rust.__version__}],
              name='native12_version', title='Native statistical library')
rng = random.Random(281126)
age = [rng.uniform(25, 75) for _ in range(60)]
baseline = [rng.gauss(45, 9) for _ in age]
outcome = [5 + .24*a + .7*b + rng.gauss(0, 4 + a/30) for a,b in zip(age,baseline)]
fit = rust.regressione_multipla(outcome, [age,baseline], nomi=['Age','Baseline'], diagnostica=True)
# Output keys are checked against the native result; choose the fields present
# instead of rounding numbers or translating user-supplied variable names.
mzpjShowTable([{key:value for key,value in row.items() if key not in ('std_beta','vif')}
               for row in fit['coefficients']], name='native12_ols',
              title='Multiple regression: classical and HC3 inference',
              notes='HC3 uses leverage-adjusted residual variances; classical and HC3 intervals are distinct. Independent observations are assumed.')
mzpjShowTable([{key:fit[key] for key in ('n','df_model','df_residual','r_squared','r_squared_adj','f_statistic','f_p_value') if key in fit}],
              name='native12_model',title='OLS model fit')
sh = rust.shapiro_wilk(fit['residuals'])
mzpjShowTable([sh], name='native12_shapiro',title='Shapiro-Wilk: fitted residuals',
              notes='An exploratory diagnostic on estimated residuals; this alone does not establish model adequacy.')
groups = [outcome[:20],outcome[20:40],outcome[40:]]
group_tests=[rust.levene(groups,centro='median'),rust.kruskal_wallis(groups)]
mzpjShowTable([{k:v for k,v in row.items() if isinstance(v,(str,int,float,bool)) or v is None} for row in group_tests],
              name='native12_group_tests',title='Brown-Forsythe and Kruskal-Wallis on synthetic groups')
mzpjShowTable(rust.dunn_posthoc(groups),name='native12_dunn',title='Dunn pairwise comparisons (Holm)',
              notes='Synthetic groups are defined by row blocks, without a clinical interpretation.')
fisher = rust.fisher_esatto([[10,3],[2,15]])
mzpjShowTable([fisher],name='native12_fisher',title='Fisher exact 2x2 test and conditional odds ratio')
probabilities = [.001,.025,.5,.975,.999]
mzpjShowTable([{'Probability':p,'Normal quantile':rust.normale_quantile(p),
                't quantile (df=12)':rust.t_quantile(p,12),
                'Chi-square quantile (df=4)':rust.chi2_quantile(p,4)} for p in probabilities],
              name='native12_distributions',title='Probability distributions, computed in Rust')
print('82_native_inference: completed with native version',rust.__version__)
