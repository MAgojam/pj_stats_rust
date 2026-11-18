# test.py - Test suite per la libreria pj_stats_rust
import sys
import os
sys.path.insert(0, os.environ.get("PJ_NATIVE_PATH", os.path.join(os.path.dirname(__file__), "dist", "python")))
import pj_stats_rust

print("=== 1. Test Descrittive Complete e Robuste ===")
dati = [18.5, 22.0, 24.5, 19.0, 28.0, 30.0, 25.5, 21.0, 23.5]
desc = pj_stats_rust.descrittive_complete(dati)
for k, v in desc.items():
    print(f"  {k:15}: {v:.4f}" if isinstance(v, float) else f"  {k:15}: {v}")

print("\n=== 2. Test Correlazione di Pearson con p-value analitico ===")
x = [10.0, 20.0, 30.0, 40.0, 50.0]
y = [12.0, 25.0, 28.0, 44.0, 52.0]
r_res = pj_stats_rust.correlazione_pearson(x, y)
print(f"  r: {r_res['r']:.4f}, t: {r_res['t_stat']:.4f}, df: {r_res['df']}, p: {r_res['p_value']:.4e}")

print("\n=== 3. Test ANOVA Robusta (Fisher, Welch, Kruskal-Wallis) ===")
y_anova = [5.1, 4.9, 4.7, 4.6, 7.0, 6.4, 6.9, 5.5, 6.3, 5.8, 7.1, 6.3]
g_anova = ['setosa', 'setosa', 'setosa', 'setosa', 'versicolor', 'versicolor', 'versicolor', 'versicolor', 'virginica', 'virginica', 'virginica', 'virginica']
for row in pj_stats_rust.anova_robusta(y_anova, g_anova):
    print(f"  {row['Metodo']:40}: Stat={row['Statistica']:.4f}, p={row['p_value']:.4e}, Eta_Sq={row['Eta_Sq']:.4f}")

print("\n=== 4. Test ANCOVA Robusta (con Covariata e Medie Aggiustate) ===")
cov = [3.5, 3.0, 3.2, 3.1, 3.2, 3.2, 3.1, 2.3, 3.3, 2.7, 3.0, 2.9]
ancova = pj_stats_rust.ancova_robusta(y_anova, g_anova, cov)
for eff in ancova['Effetti']:
    print(f"  Effetto: {eff['Effetto']:25} | F={eff['F']:.4f} | p={eff['p_value']:.4e} | Partial_Eta_Sq={eff['Partial_Eta_Sq']:.4f}")
print("  Medie aggiustate:")
for m in ancova['Medie_Aggiustate']:
    print(f"    Gruppo {m['Gruppo']:12}: Osservata={m['Media_Osservata']:.4f} -> Aggiustata={m['Media_Aggiustata']:.4f} (SE={m['SE_Aggiustata']:.4f})")

print("\n=== 5. Test MANOVA Multivariata Robusta (Pillai, Wilks, Hotelling) ===")
y_multivariate = {
    'Petal_Length': [1.4, 1.4, 1.3, 1.5, 4.7, 4.5, 4.9, 4.0, 6.0, 5.1, 5.9, 5.6],
    'Petal_Width':  [0.2, 0.2, 0.2, 0.2, 1.4, 1.5, 1.5, 1.3, 2.5, 1.9, 2.1, 1.8]
}
for res in pj_stats_rust.manova_robusta(y_multivariate, g_anova):
    print(f"  {res['Statistica']:25}: Val={res['Valore']:.4f}, F={res['F_Approx']:.4f}, p={res['p_value']:.4e}")

print("\n=== 6. Test MANCOVA Multivariata con Covariata ===")
for res in pj_stats_rust.mancova_robusta(y_multivariate, g_anova, y_anova):
    print(f"  {res['Statistica']:25}: Val={res['Valore']:.4f}, F={res['F_Approx']:.4f}, p={res['p_value']:.4e}")

print("\n=== 7. Test Bootstrap Resampling (10.000 repliche in Rust) ===")
boot = pj_stats_rust.bootstrap_media(dati, n_reps=10000)
print(f"  Media originale: {boot['media_originale']:.4f}, Media boot: {boot['media_bootstrap']:.4f}, SE: {boot['se_bootstrap']:.4f}")
