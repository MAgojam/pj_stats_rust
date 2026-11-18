// src/regression.rs
// Regressione lineare ordinaria (OLS) univariata e calcolo diagnostiche.

use crate::distributions::{student_t_quantile, student_t_two_tailed_p};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn ols_semplice<'py>(py: Python<'py>, x: &[f64], y: &[f64]) -> PyResult<Bound<'py, PyDict>> {
    crate::validation::finite(x, "x")?;
    crate::validation::finite(y, "y")?;
    if x.len() != y.len() {
        return Err(PyValueError::new_err(
            "I vettori X e Y devono avere la stessa lunghezza.",
        ));
    }
    let n = x.len();
    if n < 3 {
        return Err(PyValueError::new_err(
            "Servono almeno 3 osservazioni per la regressione.",
        ));
    }

    let n_f = n as f64;
    let mx = crate::validation::mean(x);
    let my = crate::validation::mean(y);

    let mut ss_xx = 0.0;
    let mut ss_yy = 0.0;
    let mut ss_xy = 0.0;

    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        ss_xx += dx * dx;
        ss_yy += dy * dy;
        ss_xy += dx * dy;
    }

    if !ss_xx.is_finite() || !ss_yy.is_finite() || !ss_xy.is_finite() {
        return Err(PyValueError::new_err(
            "Regression cross-products exceed finite range.",
        ));
    }
    if ss_xx == 0.0 {
        return Err(PyValueError::new_err(
            "La variabile predittore X ha varianza nulla.",
        ));
    }

    let beta1 = ss_xy / ss_xx;
    let beta0 = my - beta1 * mx;

    // Calcolo residui e somma dei quadrati dei residui (SSR / SSE)
    let mut sse = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let y_pred = beta0 + beta1 * xi;
        let residuo = yi - y_pred;
        sse += residuo * residuo;
    }

    if ss_yy == 0.0 || !sse.is_finite() || sse <= f64::EPSILON * ss_yy {
        return Err(PyValueError::new_err(
            "Regression inference requires positive finite residual variance.",
        ));
    }
    let df_residui = (n - 2) as f64;
    let s2 = sse / df_residui;
    let rmse = s2.sqrt();

    let se_beta1 = (s2 / ss_xx).sqrt();
    let se_beta0 = (s2 * (1.0 / n_f + mx * mx / ss_xx)).sqrt();

    let t_beta1 = beta1 / se_beta1;
    let p_beta1 = student_t_two_tailed_p(t_beta1.abs(), df_residui);

    let t_beta0 = beta0 / se_beta0;
    let p_beta0 = student_t_two_tailed_p(t_beta0.abs(), df_residui);

    let t_crit = student_t_quantile(0.975, df_residui);
    let ci_95_beta1_lower = beta1 - t_crit * se_beta1;
    let ci_95_beta1_upper = beta1 + t_crit * se_beta1;

    let r2 = if ss_yy > 0.0 {
        (ss_xy * ss_xy) / (ss_xx * ss_yy)
    } else {
        0.0
    };
    let r2_adj = 1.0 - (1.0 - r2) * ((n_f - 1.0) / df_residui);

    let f_stat = t_beta1 * t_beta1; // Per regressione semplice F = t^2
    let p_f = p_beta1;

    let dict = PyDict::new(py);
    dict.set_item("n", n)?;
    dict.set_item("intercetta", beta0)?;
    dict.set_item("se_intercetta", se_beta0)?;
    dict.set_item("t_intercetta", t_beta0)?;
    dict.set_item("p_intercetta", p_beta0)?;

    dict.set_item("pendenza", beta1)?;
    dict.set_item("se_pendenza", se_beta1)?;
    dict.set_item("t_pendenza", t_beta1)?;
    dict.set_item("p_pendenza", p_beta1)?;
    dict.set_item("ci_95_pendenza_lower", ci_95_beta1_lower)?;
    dict.set_item("ci_95_pendenza_upper", ci_95_beta1_upper)?;

    dict.set_item("r2", r2)?;
    dict.set_item("r2_adj", r2_adj)?;
    dict.set_item("f_stat", f_stat)?;
    dict.set_item("df_model", 1)?;
    dict.set_item("df_residui", n - 2)?;
    dict.set_item("p_model", p_f)?;
    dict.set_item("rmse", rmse)?;

    Ok(dict)
}
