// src/lib.rs
// Modulo principale pj_stats_rust per Python ed integrazione jamovi Pj.

pub mod anova;
pub mod batch;
pub mod bootstrap;
pub mod bootstrap_ci;
pub mod contingency;
pub mod correlation;
pub mod descriptives;
pub mod descrittive_extra;
pub mod distributions;
pub mod distributions_api;
pub mod effetti;
pub mod hypothesis;
pub mod linear;
pub mod manova;
pub mod matrix;
pub mod non_parametrici;
pub mod noncentrale;
pub mod posthoc;
pub mod potenza;
pub mod presupposti;
pub mod regression;
pub mod regression_multipla;
pub mod repeated;
pub mod repeated_api;
pub mod ricampionamento;
pub mod ttest_colonne;
pub mod validation;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

/// Calcola la somma di una lista di numeri
#[pyfunction]
fn calcola_somma(dati: Vec<f64>) -> PyResult<f64> {
    validation::finite(&dati, "dati")?;
    let result = validation::compensated_sum(dati.into_iter());
    if !result.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Sum exceeds finite range.",
        ));
    }
    Ok(result)
}

/// Calcola la media aritmetica
#[pyfunction]
fn calcola_media(dati: Vec<f64>) -> PyResult<f64> {
    if dati.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "The data list cannot be empty.",
        ));
    }
    validation::finite(&dati, "dati")?;
    Ok(validation::mean(&dati))
}

/// Statistiche descrittive univariata complete (media, mediana, SD, SE, varianza, min, max, Q1, Q3, IQR, MAD, Skewness, Kurtosis, CI 95%)
#[pyfunction]
fn descrittive_complete<'py>(py: Python<'py>, dati: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
    descriptives::descrittive_univariate(py, &dati)
}

/// Calcola i quantili di una serie numerica (default: [0.25, 0.50, 0.75])
#[pyfunction]
#[pyo3(signature = (dati, prob=None))]
fn quantili(dati: Vec<f64>, prob: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
    let p = prob.unwrap_or_else(|| vec![0.25, 0.50, 0.75]);
    validation::finite(&dati, "dati")?;
    if dati.is_empty() || p.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Quantiles require nonempty finite data and probabilities in [0,1].",
        ));
    }
    Ok(descriptives::calcola_quantili_f64(dati, &p))
}

/// Calcola frequenze assolute, relative e percentuali per colonne categoriche
#[pyfunction]
fn frequenze<'py>(py: Python<'py>, valori: Vec<String>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    descriptives::frequenze_categoriche(py, &valori)
}

/// Calcola la correlazione di Pearson con statistica t, p-value analitico e CI 95%
#[pyfunction]
fn correlazione_pearson<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    correlation::pearson_completa(py, &x, &y)
}

/// Calcola la correlazione dei ranghi di Spearman con p-value
#[pyfunction]
fn correlazione_spearman<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    correlation::spearman_completa(py, &x, &y)
}

/// Calcola la matrice di correlazione a coppie (pairwise) tra colonne numeriche di jamovi
#[pyfunction]
#[pyo3(signature = (colonne, metodo=None))]
fn matrice_correlazione<'py>(
    py: Python<'py>,
    colonne: HashMap<String, Vec<f64>>,
    metodo: Option<String>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let m = metodo.unwrap_or_else(|| "pearson".to_string());
    correlation::matrice_correlazione(py, colonne, &m)
}

/// T-Test a campione singolo contro una media teorica mu0 (default mu0 = 0.0)
#[pyfunction]
#[pyo3(signature = (dati, mu0=None))]
fn ttest_campione_singolo<'py>(
    py: Python<'py>,
    dati: Vec<f64>,
    mu0: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    hypothesis::ttest_singolo(py, &dati, mu0.unwrap_or(0.0))
}

/// T-Test per due campioni indipendenti (Student o Welch con Cohen's d e CI 95%)
#[pyfunction]
#[pyo3(signature = (g1, g2, var_uguali=None))]
fn ttest_indipendente<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
    var_uguali: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    hypothesis::ttest_indipendente(py, &g1, &g2, var_uguali.unwrap_or(false))
}

/// T-Test per campioni appaiati / misure ripetute
#[pyfunction]
fn ttest_appaiato<'py>(
    py: Python<'py>,
    prima: Vec<f64>,
    dopo: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    hypothesis::ttest_appaiato(py, &prima, &dopo)
}

/// Test non parametrico di Mann-Whitney U per due campioni indipendenti
#[pyfunction]
fn mann_whitney_u<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    hypothesis::mann_whitney_u(py, &g1, &g2)
}

/// Regressione lineare semplice OLS con coefficienti, SE, t, p-value, R2 e F-statistic
#[pyfunction]
fn regressione_lineare<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    regression::ols_semplice(py, &x, &y)
}

/// ANOVA a una via: Classica (Fisher), Welch (Eteroschedastica robusta) e Kruskal-Wallis (Ranghi)
#[pyfunction]
fn anova_robusta<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    gruppi: Vec<String>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    anova::anova_robusta_impl(py, &y, &gruppi)
}

/// ANCOVA robusta: Confronto tra gruppi controllando per covariata continua con medie stimate aggiustate
#[pyfunction]
fn ancova_robusta<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    gruppi: Vec<String>,
    covariata: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    anova::ancova_robusta_impl(py, &y, &gruppi, &covariata)
}

/// MANOVA: Analisi multivariata della varianza per più risposte Y (Wilks' Lambda, Pillai's Trace, Hotelling)
#[pyfunction]
fn manova_robusta<'py>(
    py: Python<'py>,
    y_vars: HashMap<String, Vec<f64>>,
    gruppi: Vec<String>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    manova::manova_robusta_impl(py, y_vars, gruppi)
}

/// MANCOVA: Analisi multivariata della varianza controllando per covariata continua
#[pyfunction]
fn mancova_robusta<'py>(
    py: Python<'py>,
    y_vars: HashMap<String, Vec<f64>>,
    gruppi: Vec<String>,
    covariata: Vec<f64>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    manova::mancova_robusta_impl(py, y_vars, gruppi, covariata)
}

/// Ricampionamento Bootstrap riproducibile in Rust per la media (default: 10000 repliche, alpha = 0.05)
#[pyfunction]
#[pyo3(signature = (dati, n_reps=None, alpha=None, seed=123456789))]
fn bootstrap_media<'py>(
    py: Python<'py>,
    dati: Vec<f64>,
    n_reps: Option<usize>,
    alpha: Option<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    bootstrap::bootstrap_impl(
        py,
        &dati,
        n_reps.unwrap_or(10000),
        alpha.unwrap_or(0.05),
        seed,
        "media",
    )
}

/// Definizione del modulo Python compilato in Rust
#[pymodule]
fn pj_stats_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(descrittive_extra::descrittive_extra, m)?)?;
    m.add_function(wrap_pyfunction!(ttest_colonne::ttest_colonne, m)?)?;
    m.add_function(wrap_pyfunction!(posthoc::range_studentizzato_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(posthoc::range_studentizzato_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(posthoc::tukey_hsd, m)?)?;
    m.add_function(wrap_pyfunction!(posthoc::games_howell, m)?)?;
    m.add_function(wrap_pyfunction!(potenza::potenza_t, m)?)?;
    m.add_function(wrap_pyfunction!(potenza::numerosita_t, m)?)?;
    m.add_function(wrap_pyfunction!(potenza::potenza_anova, m)?)?;
    m.add_function(wrap_pyfunction!(potenza::numerosita_anova, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(calcola_somma, m)?)?;
    m.add_function(wrap_pyfunction!(calcola_media, m)?)?;
    m.add_function(wrap_pyfunction!(descrittive_complete, m)?)?;
    m.add_function(wrap_pyfunction!(quantili, m)?)?;
    m.add_function(wrap_pyfunction!(frequenze, m)?)?;
    m.add_function(wrap_pyfunction!(correlazione_pearson, m)?)?;
    m.add_function(wrap_pyfunction!(correlazione_spearman, m)?)?;
    m.add_function(wrap_pyfunction!(matrice_correlazione, m)?)?;
    m.add_function(wrap_pyfunction!(ttest_campione_singolo, m)?)?;
    m.add_function(wrap_pyfunction!(ttest_indipendente, m)?)?;
    m.add_function(wrap_pyfunction!(ttest_appaiato, m)?)?;
    m.add_function(wrap_pyfunction!(mann_whitney_u, m)?)?;
    m.add_function(wrap_pyfunction!(regressione_lineare, m)?)?;
    m.add_function(wrap_pyfunction!(anova_robusta, m)?)?;
    m.add_function(wrap_pyfunction!(ancova_robusta, m)?)?;
    m.add_function(wrap_pyfunction!(manova_robusta, m)?)?;
    m.add_function(wrap_pyfunction!(mancova_robusta, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_media, m)?)?;
    m.add_function(wrap_pyfunction!(batch::correggi_p, m)?)?;
    m.add_function(wrap_pyfunction!(batch::contingenza, m)?)?;
    m.add_function(wrap_pyfunction!(batch::statistiche_righe, m)?)?;
    m.add_function(wrap_pyfunction!(batch::bootstrap_statistica, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_ci::bootstrap_ci, m)?)?;
    m.add_function(wrap_pyfunction!(contingency::fisher_esatto, m)?)?;
    m.add_function(wrap_pyfunction!(contingency::mcnemar, m)?)?;
    m.add_function(wrap_pyfunction!(contingency::chi2_yates, m)?)?;
    m.add_function(wrap_pyfunction!(contingency::g_test, m)?)?;
    m.add_function(wrap_pyfunction!(contingency::associazione_tabella, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::normale_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::normale_sf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::normale_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::t_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::t_sf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::t_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::chi2_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::chi2_sf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::chi2_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::f_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::f_sf, m)?)?;
    m.add_function(wrap_pyfunction!(distributions_api::f_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(repeated_api::rm_anova, m)?)?;
    m.add_function(wrap_pyfunction!(repeated_api::rm_ancova, m)?)?;
    m.add_function(wrap_pyfunction!(repeated_api::rm_manova, m)?)?;
    m.add_function(wrap_pyfunction!(repeated_api::rm_mancova, m)?)?;
    m.add_function(wrap_pyfunction!(
        regression_multipla::regressione_multipla,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(presupposti::shapiro_wilk, m)?)?;
    m.add_function(wrap_pyfunction!(presupposti::levene, m)?)?;
    m.add_function(wrap_pyfunction!(non_parametrici::wilcoxon_signed_rank, m)?)?;
    m.add_function(wrap_pyfunction!(non_parametrici::kruskal_wallis, m)?)?;
    m.add_function(wrap_pyfunction!(non_parametrici::dunn_posthoc, m)?)?;
    m.add_function(wrap_pyfunction!(non_parametrici::kendall_tau, m)?)?;
    m.add_function(wrap_pyfunction!(effetti::effetto_hedges, m)?)?;
    m.add_function(wrap_pyfunction!(effetti::effetto_hedges_appaiato, m)?)?;
    m.add_function(wrap_pyfunction!(effetti::cliff_delta, m)?)?;
    m.add_function(wrap_pyfunction!(effetti::rank_biserial, m)?)?;
    m.add_function(wrap_pyfunction!(effetti::rank_biserial_appaiato, m)?)?;
    m.add_function(wrap_pyfunction!(noncentrale::nct_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(noncentrale::ncf_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(ricampionamento::test_permutazione, m)?)?;
    m.add_function(wrap_pyfunction!(
        ricampionamento::test_permutazione_appaiato,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        ricampionamento::test_permutazione_correlazione,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(ricampionamento::bootstrap_confronto, m)?)?;
    m.add_function(wrap_pyfunction!(
        ricampionamento::bootstrap_correlazione,
        m
    )?)?;
    Ok(())
}

#[cfg(test)]
mod numerical_tests;
