# Pj example: tests and association measures for contingency tables, computed in Rust.
import pj_stats_rust as rust

# 2x2 table: rows = groups, columns = outcome (first column = event)
table = [[10, 3], [2, 15]]
fisher = rust.fisher_esatto(table)
pearson = rust.contingenza(table)
yates = rust.chi2_yates(table)
g22 = rust.g_test(table)
rows = [
    {'Test': 'Fisher exact (two-sided)', 'Statistic': None, 'df': None, 'p': fisher['p_value']},
    {'Test': 'Pearson chi-square', 'Statistic': pearson['chi2'], 'df': pearson['df'], 'p': pearson['p_value']},
    {'Test': 'Chi-square, Yates correction', 'Statistic': yates['chi2'], 'df': yates['df'], 'p': yates['p_value']},
    {'Test': 'G-test', 'Statistic': g22['g'], 'df': g22['df'], 'p': g22['p_value']},
]
mzpjShowTable(rows, name='ct_tests', title='Tests on a 2x2 table')

assoc = rust.associazione_tabella(table)
mzpjShowTable([
    {'Measure': 'Odds ratio (conditional MLE)', 'Estimate': fisher['odds_ratio'],
     'Lower 95% CI': fisher['ci_lower'], 'Upper 95% CI': fisher['ci_upper']},
    {'Measure': 'Odds ratio (Wald)', 'Estimate': assoc['odds_ratio'],
     'Lower 95% CI': assoc['or_ci_lower'], 'Upper 95% CI': assoc['or_ci_upper']},
    {'Measure': 'Risk ratio', 'Estimate': assoc['risk_ratio'],
     'Lower 95% CI': assoc['rr_ci_lower'], 'Upper 95% CI': assoc['rr_ci_upper']},
    {'Measure': 'Risk difference', 'Estimate': assoc['risk_difference'],
     'Lower 95% CI': assoc['rd_ci_lower'], 'Upper 95% CI': assoc['rd_ci_upper']},
    {'Measure': 'Phi', 'Estimate': assoc['phi'], 'Lower 95% CI': None, 'Upper 95% CI': None},
    {'Measure': "Cramer's V (bias-corrected)", 'Estimate': assoc['cramers_v_corrected'],
     'Lower 95% CI': None, 'Upper 95% CI': None},
], name='ct_assoc', title='Association measures')

# Paired binary data (before/after): McNemar
mc = rust.mcnemar([[794, 86], [150, 570]])
mzpjShowTable([{'Test': mc['method'], 'Statistic': mc['statistic'], 'df': mc['df'],
                'p (asymptotic)': mc['p_value'], 'p (exact)': mc['p_exact']}],
              name='ct_mcnemar', title='McNemar test (discordant pairs: %d and %d)' % (mc['b'], mc['c']))

# r x c table: G-test with and without Williams correction
big = [[10, 20, 30], [20, 15, 10]]
rows = []
for williams in (False, True):
    r = rust.g_test(big, williams=williams)
    rows.append({'Test': r['method'], 'G': r['g'], 'df': r['df'], 'p': r['p_value'], 'Williams q': r['williams_q']})
mzpjShowTable(rows, name='ct_g', title='G-test on a 2x3 table')
