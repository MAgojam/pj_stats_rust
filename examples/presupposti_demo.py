# Pj example: assumption checks (Shapiro-Wilk normality, Levene / Brown-Forsythe) in Rust.
# Works with jamovi's built-in "iris" dataset: put numeric variables and "Species" in "Variables".
import pj_stats_rust as rust
from pj_stats_rust import pj_helpers as h

numeric = h.colonne_numeriche(data)
categorical = h.colonne_categoriche(data, escludi=tuple(numeric))
if not numeric:
    raise ValueError('Select at least one numeric variable.')

sw_rows = []
for name, vals in numeric.items():
    clean = [v for v in vals if v == v]
    r = rust.shapiro_wilk(clean)
    sw_rows.append({'Variable': name, 'Group': 'All', 'N': r['n'], 'W': r['statistic'], 'p': r['p_value']})

if categorical:
    g_name, g_vals = next(iter(categorical.items()))
    for name, vals in numeric.items():
        grouped = {}
        for v, g in zip(vals, g_vals):
            if v == v and g is not None and str(g).strip() != '':
                grouped.setdefault(str(g), []).append(v)
        for grp, g_list in grouped.items():
            if len(g_list) >= 3:
                r = rust.shapiro_wilk(g_list)
                sw_rows.append({'Variable': name, 'Group': grp, 'N': r['n'], 'W': r['statistic'], 'p': r['p_value']})

    lev_rows = []
    for name, vals in numeric.items():
        grouped = {}
        for v, g in zip(vals, g_vals):
            if v == v and g is not None and str(g).strip() != '':
                grouped.setdefault(str(g), []).append(v)
        groups = list(grouped.values())
        if len(groups) >= 2:
            for center in ('median', 'mean'):
                r = rust.levene(groups, centro=center)
                lev_rows.append({
                    'Variable': name,
                    'Grouping': g_name,
                    'Center': center,
                    'F': r['statistic'],
                    'df1': r['df1'],
                    'df2': r['df2'],
                    'p': r['p_value'],
                })
    mzpjShowTable(lev_rows, name='levene_res', title='Levene / Brown-Forsythe homogeneity of variance',
        notes="center='median' is the Brown-Forsythe test (robust to non-normality); center='mean' is the classic Levene test.")

mzpjShowTable(sw_rows, name='shapiro_res', title='Shapiro-Wilk normality tests',
    notes='Royston AS R94 algorithm (3 <= N <= 5000). H0: sample comes from a normal distribution (p < .05 suggests departure from normality).')
