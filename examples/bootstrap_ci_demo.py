# Pj example: bootstrap confidence intervals (percentile, basic, BCa) computed in Rust.
# Put one or more numeric variables in "Variables". Results are reproducible for a given seed
# and do not depend on the number of threads used.
import pj_stats_rust as rust
from pj_stats_rust import pj_helpers as h

numeric = h.colonne_numeriche(data)
if not numeric:
    raise ValueError('Select at least one numeric variable.')

mean_rows = h.bootstrap_per_variabile(numeric, statistica='media', metodo='bca', n_reps=10000, seed=123)
median_rows = h.bootstrap_per_variabile(numeric, statistica='mediana', metodo='bca', n_reps=10000, seed=123)
mzpjShowTable(h.etichette_en(mean_rows + median_rows), name='boot_bca',
              title='Bootstrap 95% BCa intervals (10000 resamples)')

# Same data, three interval methods side by side (first variable, mean)
name, values = next(iter(numeric.items()))
clean = [v for v in values if v == v]
rows = []
for method in ('percentile', 'basic', 'bca'):
    r = rust.bootstrap_ci(clean, statistica='media', metodo=method, n_reps=10000, seed=123)
    rows.append({'Method': method, 'Estimate': r['stima_originale'], 'Bias': r['bias'],
                 'Bootstrap SE': r['se_bootstrap'], 'Lower CI': r['ci_lower'], 'Upper CI': r['ci_upper']})
mzpjShowTable(rows, name='boot_methods', title='Interval methods for the mean of ' + name)
