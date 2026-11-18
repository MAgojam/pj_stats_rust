// src/hypothesis.rs
// Test d'ipotesi inferenziali: T-test (Student, Welch, appaiato, one-sample) e Mann-Whitney U.

use crate::distributions::{normal_two_tailed_p, student_t_quantile, student_t_two_tailed_p};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Statistiche base di supporto
fn stat_base(dati: &[f64]) -> (usize, f64, f64) {
    let n = dati.len();
    let n_f = n as f64;
    let m = crate::validation::mean(dati);
    let var = dati.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (n_f - 1.0);
    (n, m, var)
}

/// T-Test a campione singolo contro valore teorico mu0
pub fn ttest_singolo<'py>(py: Python<'py>, dati: &[f64], mu0: f64) -> PyResult<Bound<'py, PyDict>> {
    crate::validation::finite(dati, "dati")?;
    if !mu0.is_finite() {
        return Err(PyValueError::new_err("mu0 must be finite."));
    }
    if dati.len() < 2 {
        return Err(PyValueError::new_err(
            "Servono almeno 2 osservazioni per il t-test.",
        ));
    }
    let (n, media, var) = stat_base(dati);
    if !var.is_finite() || var <= 0.0 {
        return Err(PyValueError::new_err(
            "The t-test requires positive finite variance.",
        ));
    }
    let dev_std = var.sqrt();
    let se = dev_std / (n as f64).sqrt();
    let df = (n - 1) as f64;
    let t_stat = (media - mu0) / se;
    let p_value = student_t_two_tailed_p(t_stat.abs(), df);
    let cohen_d = (media - mu0) / dev_std;

    let t_crit = student_t_quantile(0.975, df);
    let ci_95_lower = media - t_crit * se;
    let ci_95_upper = media + t_crit * se;

    let dict = PyDict::new(py);
    dict.set_item("Test", "One Sample t-test")?;
    dict.set_item("n", n)?;
    dict.set_item("media", media)?;
    dict.set_item("mu_teorica", mu0)?;
    dict.set_item("diff_media", media - mu0)?;
    dict.set_item("dev_std", dev_std)?;
    dict.set_item("se", se)?;
    dict.set_item("t_stat", t_stat)?;
    dict.set_item("df", df)?;
    dict.set_item("p_value", p_value)?;
    dict.set_item("cohen_d", cohen_d)?;
    dict.set_item("ci_95_lower", ci_95_lower)?;
    dict.set_item("ci_95_upper", ci_95_upper)?;
    Ok(dict)
}

/// T-Test per due campioni indipendenti (Student con varianze uguali o Welch con varianze disuguali)
pub fn ttest_indipendente<'py>(
    py: Python<'py>,
    g1: &[f64],
    g2: &[f64],
    var_uguali: bool,
) -> PyResult<Bound<'py, PyDict>> {
    crate::validation::finite(g1, "g1")?;
    crate::validation::finite(g2, "g2")?;
    if g1.len() < 2 || g2.len() < 2 {
        return Err(PyValueError::new_err(
            "Ogni gruppo deve contenere almeno 2 osservazioni.",
        ));
    }

    let (n1, m1, v1) = stat_base(g1);
    let (n2, m2, v2) = stat_base(g2);
    let n1_f = n1 as f64;
    let n2_f = n2 as f64;

    if !v1.is_finite() || !v2.is_finite() || v1 + v2 <= 0.0 {
        return Err(PyValueError::new_err(
            "The t-test requires positive finite pooled variance.",
        ));
    }
    let diff_medie = m1 - m2;

    let (t_stat, df, se_diff, test_name) = if var_uguali {
        // Student t-test pooled
        let df_pool = n1_f + n2_f - 2.0;
        let s_pool_sq = ((n1_f - 1.0) * v1 + (n2_f - 1.0) * v2) / df_pool;
        let se = (s_pool_sq * (1.0 / n1_f + 1.0 / n2_f)).sqrt();
        let t = diff_medie / se;
        (t, df_pool, se, "Student's t-test (Equal Variances)")
    } else {
        // Welch's t-test (Satterthwaite df)
        let se = (v1 / n1_f + v2 / n2_f).sqrt();
        let num_df = (v1 / n1_f + v2 / n2_f).powi(2);
        let den_df = (v1 / n1_f).powi(2) / (n1_f - 1.0) + (v2 / n2_f).powi(2) / (n2_f - 1.0);
        let df_welch = num_df / den_df;
        let t = diff_medie / se;
        (t, df_welch, se, "Welch's t-test (Unequal Variances)")
    };

    let p_value = student_t_two_tailed_p(t_stat.abs(), df);

    // Cohen's d (pooled standard deviation)
    let s_pooled = (((n1_f - 1.0) * v1 + (n2_f - 1.0) * v2) / (n1_f + n2_f - 2.0)).sqrt();
    let cohen_d = diff_medie / s_pooled;

    // Intervallo di confidenza 95% della differenza tra medie
    let t_crit = student_t_quantile(0.975, df);
    let ci_95_lower = diff_medie - t_crit * se_diff;
    let ci_95_upper = diff_medie + t_crit * se_diff;

    let dict = PyDict::new(py);
    dict.set_item("Test", test_name)?;
    dict.set_item("n1", n1)?;
    dict.set_item("n2", n2)?;
    dict.set_item("media_g1", m1)?;
    dict.set_item("media_g2", m2)?;
    dict.set_item("diff_medie", diff_medie)?;
    dict.set_item("se_diff", se_diff)?;
    dict.set_item("t_stat", t_stat)?;
    dict.set_item("df", df)?;
    dict.set_item("p_value", p_value)?;
    dict.set_item("cohen_d", cohen_d)?;
    dict.set_item("ci_95_lower", ci_95_lower)?;
    dict.set_item("ci_95_upper", ci_95_upper)?;
    Ok(dict)
}

/// T-Test per campioni appaiati (Paired samples t-test)
pub fn ttest_appaiato<'py>(
    py: Python<'py>,
    prima: &[f64],
    dopo: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    crate::validation::finite(prima, "prima")?;
    crate::validation::finite(dopo, "dopo")?;
    if prima.len() != dopo.len() {
        return Err(PyValueError::new_err(
            "I due campioni appaiati devono avere la stessa lunghezza.",
        ));
    }
    let n = prima.len();
    if n < 2 {
        return Err(PyValueError::new_err(
            "Servono almeno 2 coppie di osservazioni.",
        ));
    }

    let diffs: Vec<f64> = prima
        .iter()
        .zip(dopo.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let (n_clean, mean_diff, var_diff) = stat_base(&diffs);
    if !var_diff.is_finite() || var_diff <= 0.0 {
        return Err(PyValueError::new_err(
            "Paired differences must have positive finite variance.",
        ));
    }
    let sd_diff = var_diff.sqrt();
    let se_diff = sd_diff / (n_clean as f64).sqrt();
    let df = (n_clean - 1) as f64;
    let t_stat = mean_diff / se_diff;
    let p_value = student_t_two_tailed_p(t_stat.abs(), df);
    let cohen_dz = mean_diff / sd_diff;

    let t_crit = student_t_quantile(0.975, df);
    let ci_95_lower = mean_diff - t_crit * se_diff;
    let ci_95_upper = mean_diff + t_crit * se_diff;

    let dict = PyDict::new(py);
    dict.set_item("Test", "Paired Samples t-test")?;
    dict.set_item("n_coppie", n_clean)?;
    dict.set_item("media_diff", mean_diff)?;
    dict.set_item("sd_diff", sd_diff)?;
    dict.set_item("se_diff", se_diff)?;
    dict.set_item("t_stat", t_stat)?;
    dict.set_item("df", df)?;
    dict.set_item("p_value", p_value)?;
    dict.set_item("cohen_dz", cohen_dz)?;
    dict.set_item("ci_95_lower", ci_95_lower)?;
    dict.set_item("ci_95_upper", ci_95_upper)?;
    Ok(dict)
}

/// Test U di Mann-Whitney (non parametrico per due campioni indipendenti)
pub fn mann_whitney_u<'py>(
    py: Python<'py>,
    g1: &[f64],
    g2: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    crate::validation::finite(g1, "g1")?;
    crate::validation::finite(g2, "g2")?;
    let n1 = g1.len();
    let n2 = g2.len();
    if n1 < 2 || n2 < 2 {
        return Err(PyValueError::new_err(
            "Ogni gruppo deve contenere almeno 2 osservazioni.",
        ));
    }

    // Combina i dati preservando il gruppo di origine (0 = g1, 1 = g2)
    let mut combinati: Vec<(f64, usize)> = Vec::with_capacity(n1 + n2);
    for &x in g1 {
        combinati.push((x, 0));
    }
    for &x in g2 {
        combinati.push((x, 1));
    }
    combinati.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let n_tot = n1 + n2;
    let mut rank_sum1 = 0.0;
    let mut tie_sum = 0.0;
    let mut i = 0;
    while i < n_tot {
        let mut j = i;
        while j < n_tot - 1 && combinati[j].0 == combinati[j + 1].0 {
            j += 1;
        }
        let ties = (j - i + 1) as f64;
        tie_sum += ties * ties * ties - ties;
        let mid_rank = (i + j + 2) as f64 / 2.0;
        for k in i..=j {
            if combinati[k].1 == 0 {
                rank_sum1 += mid_rank;
            }
        }
        i = j + 1;
    }

    let n1_f = n1 as f64;
    let n2_f = n2 as f64;
    let u1 = rank_sum1 - (n1_f * (n1_f + 1.0)) / 2.0;
    let u2 = n1_f * n2_f - u1;
    let u_stat = u1.min(u2);

    // Approssimazione normale asintotica per campioni
    let mean_u = (n1_f * n2_f) / 2.0;
    let total = (n1 + n2) as f64;
    let var_u = n1_f * n2_f / 12.0 * (total + 1.0 - tie_sum / (total * (total - 1.0)));
    if var_u <= 0.0 {
        return Err(PyValueError::new_err(
            "Mann-Whitney is undefined when all observations are tied.",
        ));
    }
    // Two-sided asymptotic test, ties and continuity correction toward the mean.
    let z_stat = -((u_stat - mean_u).abs() - 0.5).max(0.0) / var_u.sqrt();
    let p_value = normal_two_tailed_p(z_stat);

    let dict = PyDict::new(py);
    dict.set_item("Test", "Mann-Whitney U Test")?;
    dict.set_item("n1", n1)?;
    dict.set_item("n2", n2)?;
    dict.set_item("u_stat", u_stat)?;
    dict.set_item("u1", u1)?;
    dict.set_item("u2", u2)?;
    dict.set_item("method", "asymptotic, tie and continuity corrected")?;
    dict.set_item("w_rank_sum", rank_sum1)?;
    dict.set_item("z_stat", z_stat)?;
    dict.set_item("p_value", p_value)?;
    Ok(dict)
}
