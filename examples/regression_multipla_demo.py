# Pj example: multiple linear regression (OLS, HC3 robust SE, VIF, diagnostics) in Rust.
# Works with jamovi's built-in "iris" dataset: put Sepal.Length, Sepal.Width, Petal.Length,
# Petal.Width in "Variables" (the first variable is used as outcome y, the others as predictors).
import pj_stats_rust as rust
from pj_stats_rust import pj_helpers as h

numeric = h.colonne_numeriche(data)
names = list(numeric.keys())
if len(names) < 2:
    raise ValueError('Select at least 2 numeric variables (first = y, others = predictors).')

# Listwise complete cases across selected numeric variables
rows_raw = list(zip(*[numeric[k] for k in names]))
clean = [r for r in rows_raw if all(v == v for v in r)]
y = [r[0] for r in clean]
x = [[r[j] for r in clean] for j in range(1, len(names))]
pred_names = names[1:]

res = rust.regressione_multipla(y, x, nomi=pred_names, diagnostica=True)

mzpjShowTable([{
    'Outcome': names[0],
    'N': res['n'],
    'R2': res['r_squared'],
    'Adj R2': res['r_squared_adj'],
    'F': res['f'],
    'df1': res['df_model'],
    'df2': res['df_residual'],
    'p': res['f_p_value'],
    'RMSE': res['sigma'],
    'AIC': res['aic'],
    'BIC': res['bic'],
}], name='reg_fit', title='Multiple regression model fit',
    notes='OLS via Householder QR; complete-case listwise deletion across selected variables.')

coef_rows = [{
    'Term': c['term'],
    'Estimate': c['estimate'],
    'SE': c['se'],
    't': c['t'],
    'p': c['p_value'],
    'SE (HC3)': c['se_hc3'],
    'p (HC3)': c['p_hc3'],
    'Std Beta': None if c['std_beta'] != c['std_beta'] else c['std_beta'],
    'VIF': None if c['vif'] != c['vif'] else c['vif'],
} for c in res['coefficients']]
mzpjShowTable(coef_rows, name='reg_coef', title='Coefficients (classic and HC3 robust SE)',
    notes=[
        'SE (HC3) and p (HC3) are heteroskedasticity-consistent (MacKinnon-White HC3).',
        "Std Beta and VIF are omitted ('.') for the intercept.",
    ])

top_cook = sorted(enumerate(res['cooks_distance'], 1), key=lambda t: t[1], reverse=True)[:5]
mzpjShowTable([{
    'Row': idx,
    'Observed': y[idx - 1],
    'Fitted': res['fitted'][idx - 1],
    'Residual': res['residuals'][idx - 1],
    'Leverage': res['leverage'][idx - 1],
    "Cook's D": d,
} for idx, d in top_cook], name='reg_diag', title="Top 5 observations by Cook's distance",
    notes="Rule of thumb: Cook's D > 4 / N (%.4f) or Leverage > 2 * k / N (%.4f) warrants inspection." % (4.0 / res['n'], 2.0 * (len(pred_names) + 1) / res['n']))
