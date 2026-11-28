# Pj example: non-parametric tests (Kruskal-Wallis + Dunn, Wilcoxon signed-rank, Kendall tau) in Rust.
# Works with jamovi's built-in "iris" dataset: put numeric variables (e.g. Sepal.Length, Petal.Length)
# and "Species" in "Variables".
import pj_stats_rust as rust
from pj_stats_rust import pj_helpers as h

numeric = h.colonne_numeriche(data)
categorical = h.colonne_categoriche(data, escludi=tuple(numeric))
num_names = list(numeric.keys())

if numeric and categorical:
    g_name, g_vals = next(iter(categorical.items()))
    y_name = num_names[0]
    grouped = {}
    for v, g in zip(numeric[y_name], g_vals):
        if v == v and g is not None and str(g).strip() != '':
            grouped.setdefault(str(g), []).append(v)
    labels = list(grouped.keys())
    groups = [grouped[k] for k in labels]
    kw = rust.kruskal_wallis(groups, nomi=labels, post_hoc=True, correzione_p='holm')
    mzpjShowTable([{
        'Variable': y_name,
        'Grouping': g_name,
        'H': kw['statistic'],
        'df': kw['df'],
        'p': kw['p_value'],
        'Epsilon2': kw['epsilon_squared'],
    }], name='kw_main', title='Kruskal-Wallis rank sum test',
        notes=[
            'H is tie-corrected; Epsilon2 = H * (N + 1) / (N^2 - 1).',
            'Mean ranks by group: %s.' % ', '.join('%s = %.2f' % (lbl, mr) for lbl, mr in zip(labels, kw['mean_ranks'])),
        ])
    mzpjShowTable(kw['post_hoc'], name='kw_dunn', title="Dunn's post-hoc comparisons (Holm)",
        notes="Pairwise z-tests use tie-corrected pooled rank variance; p_adjusted uses Holm's step-down method.")

if len(num_names) >= 2:
    n1, n2 = num_names[0], num_names[1]
    pairs = [(a, b) for a, b in zip(numeric[n1], numeric[n2]) if a == a and b == b]
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]

    kt = rust.kendall_tau(x, y, variante='b')
    wx = rust.wilcoxon_signed_rank(x, y)
    wx_mode = 'exact' if wx['exact'] else 'asymptotic normal with continuity correction'
    mzpjShowTable([{
        'Test': "Kendall's tau-b (%s vs %s)" % (n1, n2),
        'Statistic': kt['tau'],
        'z': kt['z'],
        'p': kt['p_value'],
        'N': kt['n'],
    }, {
        'Test': 'Wilcoxon signed-rank (%s vs %s)' % (n1, n2),
        'Statistic': wx['statistic'],
        'z': None,
        'p': wx['p_value'],
        'N': wx['n_effective'],
    }], name='np_paired', title='Paired & rank correlation tests',
        notes=[
            "Kendall's tau-b: Statistic = tau-b; z = asymptotic z.",
            "Wilcoxon signed-rank: Statistic = min(W+, W-) (W+ = %.0f, W- = %.0f); p-value via %s; z is not reported ('.')."
            % (wx['w_plus'], wx['w_minus'], wx_mode),
        ])
