# Pj example: pj_helpers on top of the native Rust statistics (pj_stats_rust).
# Put numeric variables and one categorical variable (e.g. iris: Species) in "Variables".
from pj_stats_rust import pj_helpers as h

numeric = h.colonne_numeriche(data)
categorical = h.colonne_categoriche(data, escludi=tuple(numeric))
mzpjShowText('Numeric: %s | Categorical: %s' % (list(numeric), list(categorical)), name='helper_roles')

if numeric:
    mzpjShowTable(h.etichette_en(h.riepilogo_variabili(numeric)),
                  name='h_summary', title='Variable summary')

if numeric and categorical:
    y = next(iter(numeric.values()))
    g = next(iter(categorical.values()))
    mzpjShowTable(h.etichette_en(h.descrittive_per_gruppo(y, g)),
                  name='h_groups', title='Descriptives by group')
    mzpjShowTable(h.etichette_en(h.confronti_a_coppie(y, g, metodo_p='holm')),
                  name='h_pairs', title='Pairwise comparisons (Welch, Holm)')
