// src/manova.rs
// MANOVA e MANCOVA multivariate robuste ad alte prestazioni in puro Rust.

use crate::distributions::fisher_f_p_value;
use crate::matrix::Matrix;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{BTreeMap, HashMap};

/// Struttura per memorizzare le 4 statistiche multivariate canoniche
#[derive(Debug, Clone)]
pub struct MultivariateStats {
    pub wilks_lambda: f64,
    pub wilks_f: f64,
    pub wilks_df1: f64,
    pub wilks_df2: f64,
    pub wilks_p: f64,

    pub pillai_trace: f64,
    pub pillai_f: f64,
    pub pillai_df1: f64,
    pub pillai_df2: f64,
    pub pillai_p: f64,

    pub hotelling_trace: f64,
    pub hotelling_f: f64,
    pub hotelling_df1: f64,
    pub hotelling_df2: f64,
    pub hotelling_p: f64,
}

/// Calcolo delle statistiche multivariate da matrice H (Hypothesis) ed E (Error)
pub fn calcola_multivariate_stats(
    h: &Matrix,
    e: &Matrix,
    df_effect: f64,
    df_error: f64,
) -> Result<MultivariateStats, &'static str> {
    if h.rows != h.cols || e.rows != e.cols || h.rows != e.rows {
        return Err("H and E must be matching square matrices.");
    }
    // Congruence scaling preserves all test statistics and protects determinants
    // from units of measurement (e.g. metres versus micrometres).
    let mut hs = Matrix::zeros(h.rows, h.cols);
    let mut es = Matrix::zeros(e.rows, e.cols);
    let mut scales = Vec::with_capacity(e.rows);
    for i in 0..e.rows {
        let value = e.get(i, i);
        if !value.is_finite() || value <= 0.0 {
            return Err("Every response must have positive finite residual variance.");
        }
        scales.push(value.sqrt());
    }
    for r in 0..h.rows {
        for c in 0..h.cols {
            hs.set(r, c, h.get(r, c) / scales[r] / scales[c]);
            es.set(r, c, e.get(r, c) / scales[r] / scales[c]);
        }
    }
    let h = &hs;
    let e = &es;
    let p = h.rows as f64;
    let q = df_effect;
    let n_err = df_error;

    if p < 1.0 || q < 1.0 || n_err <= p {
        return Err("Gradi di libertà o dimensioni non sufficienti per il calcolo multivariato.");
    }

    let h_plus_e = h.add(e)?;
    let det_e = e.det()?;
    let det_total = h_plus_e.det()?;

    if !det_e.is_finite() || !det_total.is_finite() || det_e <= 0.0 || det_total <= 0.0 {
        return Err("Matrice totale singolare: varianza multivariata nulla.");
    }

    // 1. Wilks' Lambda (det(E) / det(H + E))
    let wilks_lambda = (det_e / det_total).clamp(0.0, 1.0);

    // Approssimazione F di Rao per Wilks' Lambda
    let s_sq = (p * p * q * q - 4.0) / (p * p + q * q - 5.0);
    let s = if s_sq > 0.0 { s_sq.sqrt() } else { 1.0 };
    let m = n_err - (p + 1.0 - q) / 2.0;
    let wilks_df1 = p * q;
    let wilks_df2 = m * s - (p * q - 2.0) / 2.0;

    let lambda_pow = wilks_lambda.powf(1.0 / s);
    let wilks_f = if lambda_pow == 0.0 {
        f64::INFINITY
    } else {
        ((1.0 - lambda_pow) / lambda_pow) * (wilks_df2 / wilks_df1)
    };
    let wilks_p = fisher_f_p_value(wilks_f, wilks_df1, wilks_df2);

    // 2. Pillai's Trace: tr(H * (H + E)^-1)
    let inv_total = h_plus_e.inv()?;
    let h_inv_tot = h.matmul(&inv_total)?;
    let pillai_trace = h_inv_tot.trace()?.clamp(0.0, p.min(q));

    let s_pillai = p.min(q);
    let m_pillai = 0.5 * ((p - q).abs() - 1.0);
    let n_pillai = (n_err - p - 1.0) / 2.0;
    let pillai_df1 = s_pillai * (2.0 * m_pillai + s_pillai + 1.0);
    let pillai_df2 = s_pillai * (2.0 * n_pillai + s_pillai + 1.0);

    let pillai_f = if pillai_trace == s_pillai {
        f64::INFINITY
    } else {
        (pillai_trace / (s_pillai - pillai_trace)) * (pillai_df2 / pillai_df1)
    };
    let pillai_p = fisher_f_p_value(pillai_f, pillai_df1, pillai_df2);

    // 3. Hotelling-Lawley Trace: tr(H * E^-1)
    let inv_e = e.inv()?;
    let h_inv_e = h.matmul(&inv_e)?;
    let hotelling_trace = h_inv_e.trace()?.max(0.0);

    let hotelling_df1 = s_pillai * (2.0 * m_pillai + s_pillai + 1.0);
    let hotelling_df2 = 2.0 * (s_pillai * n_pillai + 1.0);
    let hotelling_f = if hotelling_df1 > 0.0 && hotelling_df2 > 0.0 {
        (hotelling_trace / s_pillai) * (hotelling_df2 / hotelling_df1)
    } else {
        0.0
    };
    let hotelling_p = fisher_f_p_value(hotelling_f, hotelling_df1, hotelling_df2);

    Ok(MultivariateStats {
        wilks_lambda,
        wilks_f,
        wilks_df1,
        wilks_df2,
        wilks_p,
        pillai_trace,
        pillai_f,
        pillai_df1,
        pillai_df2,
        pillai_p,
        hotelling_trace,
        hotelling_f,
        hotelling_df1,
        hotelling_df2,
        hotelling_p,
    })
}

/// MANOVA: Analisi della varianza multivariata per più risposte Y continue tra gruppi
pub fn manova_robusta_impl<'py>(
    py: Python<'py>,
    y_vars: HashMap<String, Vec<f64>>,
    gruppi: Vec<String>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut var_names: Vec<String> = y_vars.keys().cloned().collect();
    var_names.sort();
    let p = var_names.len();
    if p < 2 {
        return Err(PyValueError::new_err(
            "La MANOVA richiede almeno 2 variabili dipendenti Y.",
        ));
    }

    let n = gruppi.len();
    for name in &var_names {
        if y_vars[name].len() != n {
            return Err(PyValueError::new_err(format!(
                "La variabile {} non ha la stessa lunghezza del gruppo.",
                name
            )));
        }
    }

    if y_vars.values().any(|v| v.len() != n) {
        return Err(PyValueError::new_err(
            "All response columns must have the same length as groups.",
        ));
    }
    // Filtraggio casi completi
    let mut complete_y = vec![Vec::new(); p];
    let mut complete_grp = Vec::new();
    let mut grp_map: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();

    for i in 0..n {
        let g = gruppi[i].trim();
        if g.is_empty() {
            continue;
        }
        let mut row_ok = true;
        let mut row_vals = Vec::with_capacity(p);
        for v_idx in 0..p {
            let val = y_vars[&var_names[v_idx]][i];
            if !val.is_finite() {
                row_ok = false;
                break;
            }
            row_vals.push(val);
        }
        if row_ok {
            for v_idx in 0..p {
                complete_y[v_idx].push(row_vals[v_idx]);
            }
            complete_grp.push(g.to_string());
            grp_map.entry(g.to_string()).or_default().push(row_vals);
        }
    }

    if grp_map.values().any(|v| v.len() < 2) {
        return Err(PyValueError::new_err(
            "Each multivariate group must have at least two complete observations.",
        ));
    }
    let n_casi = complete_grp.len();
    let k = grp_map.len();
    if k < 2 || n_casi < k + p {
        return Err(PyValueError::new_err(
            "Servono almeno 2 gruppi distinti con almeno 2 casi ciascuno per la MANOVA.",
        ));
    }

    let n_f = n_casi as f64;
    let k_f = k as f64;

    // Medie generali
    let mut grand_means = vec![0.0; p];
    for v_idx in 0..p {
        grand_means[v_idx] = complete_y[v_idx].iter().sum::<f64>() / n_f;
    }

    // Costruzione matrici H ed E (p x p)
    let mut h_mat = Matrix::zeros(p, p);
    let mut e_mat = Matrix::zeros(p, p);

    for (_grp_name, rows) in &grp_map {
        let n_i = rows.len() as f64;
        let mut group_means = vec![0.0; p];
        for row in rows {
            for v_idx in 0..p {
                group_means[v_idx] += row[v_idx];
            }
        }
        for v_idx in 0..p {
            group_means[v_idx] /= n_i;
        }

        // Between SSCP (H)
        for r in 0..p {
            let d_r = group_means[r] - grand_means[r];
            for c in 0..p {
                let d_c = group_means[c] - grand_means[c];
                let cur = h_mat.get(r, c);
                h_mat.set(r, c, cur + n_i * d_r * d_c);
            }
        }

        // Within SSCP (E)
        for row in rows {
            for r in 0..p {
                let diff_r = row[r] - group_means[r];
                for c in 0..p {
                    let diff_c = row[c] - group_means[c];
                    let cur = e_mat.get(r, c);
                    e_mat.set(r, c, cur + diff_r * diff_c);
                }
            }
        }
    }

    let df_effect = k_f - 1.0;
    let df_error = n_f - k_f;

    let mv = calcola_multivariate_stats(&h_mat, &e_mat, df_effect, df_error)
        .map_err(|e| PyValueError::new_err(e))?;

    let mut records = Vec::new();

    let r_pillai = PyDict::new(py);
    r_pillai.set_item("Statistica", "Pillai's Trace (Robusta)")?;
    r_pillai.set_item("Valore", mv.pillai_trace)?;
    r_pillai.set_item("F_Approx", mv.pillai_f)?;
    r_pillai.set_item("df1", mv.pillai_df1)?;
    r_pillai.set_item("df2", mv.pillai_df2)?;
    r_pillai.set_item("p_value", mv.pillai_p)?;
    records.push(r_pillai);

    let r_wilks = PyDict::new(py);
    r_wilks.set_item("Statistica", "Wilks' Lambda")?;
    r_wilks.set_item("Valore", mv.wilks_lambda)?;
    r_wilks.set_item("F_Approx", mv.wilks_f)?;
    r_wilks.set_item("df1", mv.wilks_df1)?;
    r_wilks.set_item("df2", mv.wilks_df2)?;
    r_wilks.set_item("p_value", mv.wilks_p)?;
    records.push(r_wilks);

    let r_hotelling = PyDict::new(py);
    r_hotelling.set_item("Statistica", "Hotelling-Lawley Trace")?;
    r_hotelling.set_item("Valore", mv.hotelling_trace)?;
    r_hotelling.set_item("F_Approx", mv.hotelling_f)?;
    r_hotelling.set_item("df1", mv.hotelling_df1)?;
    r_hotelling.set_item("df2", mv.hotelling_df2)?;
    r_hotelling.set_item("p_value", mv.hotelling_p)?;
    records.push(r_hotelling);

    Ok(records)
}

/// MANCOVA: Analisi della varianza multivariata controllando per covariata continua
pub fn mancova_robusta_impl<'py>(
    py: Python<'py>,
    y_vars: HashMap<String, Vec<f64>>,
    gruppi: Vec<String>,
    covariata: Vec<f64>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut var_names: Vec<String> = y_vars.keys().cloned().collect();
    var_names.sort();
    let p = var_names.len();
    if p < 2 {
        return Err(PyValueError::new_err(
            "La MANCOVA richiede almeno 2 variabili dipendenti Y.",
        ));
    }

    let n = gruppi.len();
    if covariata.len() != n {
        return Err(PyValueError::new_err(
            "La covariata deve avere la stessa lunghezza del gruppo.",
        ));
    }

    if y_vars.values().any(|v| v.len() != n) {
        return Err(PyValueError::new_err(
            "All response columns must have the same length as groups.",
        ));
    }
    // Filtraggio casi completi
    let mut complete_y = vec![Vec::new(); p];
    let mut complete_x = Vec::new();
    let mut complete_grp = Vec::new();
    let mut grp_map: BTreeMap<String, Vec<(Vec<f64>, f64)>> = BTreeMap::new();

    for i in 0..n {
        let g = gruppi[i].trim();
        let xi = covariata[i];
        if g.is_empty() || !xi.is_finite() {
            continue;
        }
        let mut row_ok = true;
        let mut row_vals = Vec::with_capacity(p);
        for v_idx in 0..p {
            let val = y_vars[&var_names[v_idx]][i];
            if !val.is_finite() {
                row_ok = false;
                break;
            }
            row_vals.push(val);
        }
        if row_ok {
            for v_idx in 0..p {
                complete_y[v_idx].push(row_vals[v_idx]);
            }
            complete_x.push(xi);
            complete_grp.push(g.to_string());
            grp_map
                .entry(g.to_string())
                .or_default()
                .push((row_vals, xi));
        }
    }

    if grp_map.values().any(|v| v.len() < 2) {
        return Err(PyValueError::new_err(
            "Each multivariate group must have at least two complete observations.",
        ));
    }
    let n_casi = complete_grp.len();
    let k = grp_map.len();
    if k < 2 || n_casi < k + p + 1 {
        return Err(PyValueError::new_err(
            "Servono almeno 2 gruppi distinti con almeno 2 casi ciascuno per la MANCOVA.",
        ));
    }

    let n_f = n_casi as f64;
    let k_f = k as f64;

    // Calcolo matrici SSCP totali e within-group per [Y, X]
    // Matrici E_yy (p x p), E_yx (p x 1), E_xx (1 x 1)
    let mut e_yy = Matrix::zeros(p, p);
    let mut e_yx = Matrix::zeros(p, 1);
    let mut e_xx = 0.0;

    let mut grand_y = vec![0.0; p];
    for v_idx in 0..p {
        grand_y[v_idx] = complete_y[v_idx].iter().sum::<f64>() / n_f;
    }

    for (_g_name, items) in &grp_map {
        let n_i = items.len() as f64;
        let mut m_y = vec![0.0; p];
        let mut m_x = 0.0;
        for (y_v, x_v) in items {
            for v_idx in 0..p {
                m_y[v_idx] += y_v[v_idx];
            }
            m_x += x_v;
        }
        for v_idx in 0..p {
            m_y[v_idx] /= n_i;
        }
        m_x /= n_i;

        // Within E_yy, E_yx, E_xx
        for (y_v, x_v) in items {
            let dx = x_v - m_x;
            e_xx += dx * dx;
            for r in 0..p {
                let dyr = y_v[r] - m_y[r];
                let cur_yx = e_yx.get(r, 0);
                e_yx.set(r, 0, cur_yx + dyr * dx);
                for c in 0..p {
                    let dyc = y_v[c] - m_y[c];
                    let cur_yy = e_yy.get(r, c);
                    e_yy.set(r, c, cur_yy + dyr * dyc);
                }
            }
        }
    }

    if e_xx <= 0.0 {
        return Err(PyValueError::new_err(
            "La covariata ha varianza within-group nulla.",
        ));
    }

    // Parzializzazione delle matrici E ed H rispetto alla covariata:
    // E* = E_yy - (E_yx * E_xy) / E_xx
    let mut e_star = Matrix::zeros(p, p);
    for r in 0..p {
        for c in 0..p {
            let term = (e_yx.get(r, 0) * e_yx.get(c, 0)) / e_xx;
            e_star.set(r, c, e_yy.get(r, c) - term);
        }
    }

    let x_grand = complete_x.iter().sum::<f64>() / n_f;
    let mut total_yy = Matrix::zeros(p, p);
    let mut total_yx = vec![0.0; p];
    let mut total_xx = 0.0;
    for i in 0..n_casi {
        let dx = complete_x[i] - x_grand;
        total_xx += dx * dx;
        for r in 0..p {
            let dyr = complete_y[r][i] - grand_y[r];
            total_yx[r] += dyr * dx;
            for c in 0..p {
                total_yy.set(
                    r,
                    c,
                    total_yy.get(r, c) + dyr * (complete_y[c][i] - grand_y[c]),
                );
            }
        }
    }
    let mut h_adjusted = Matrix::zeros(p, p);
    for r in 0..p {
        for c in 0..p {
            let reduced = total_yy.get(r, c) - total_yx[r] * total_yx[c] / total_xx;
            h_adjusted.set(r, c, reduced - e_star.get(r, c));
        }
    }

    // df_effect = k - 1, df_error = N - k - 1 (ridotto di 1 grado per la covariata)
    let df_effect = k_f - 1.0;
    let df_error = n_f - k_f - 1.0;

    let mv = calcola_multivariate_stats(&h_adjusted, &e_star, df_effect, df_error)
        .map_err(|e| PyValueError::new_err(e))?;

    let mut records = Vec::new();

    let r_pillai = PyDict::new(py);
    r_pillai.set_item("Effetto", "Gruppo (Aggiustato per Covariata)")?;
    r_pillai.set_item("Statistica", "Pillai's Trace (Robusta)")?;
    r_pillai.set_item("Valore", mv.pillai_trace)?;
    r_pillai.set_item("F_Approx", mv.pillai_f)?;
    r_pillai.set_item("df1", mv.pillai_df1)?;
    r_pillai.set_item("df2", mv.pillai_df2)?;
    r_pillai.set_item("p_value", mv.pillai_p)?;
    records.push(r_pillai);

    let r_wilks = PyDict::new(py);
    r_wilks.set_item("Effetto", "Gruppo (Aggiustato per Covariata)")?;
    r_wilks.set_item("Statistica", "Wilks' Lambda")?;
    r_wilks.set_item("Valore", mv.wilks_lambda)?;
    r_wilks.set_item("F_Approx", mv.wilks_f)?;
    r_wilks.set_item("df1", mv.wilks_df1)?;
    r_wilks.set_item("df2", mv.wilks_df2)?;
    r_wilks.set_item("p_value", mv.wilks_p)?;
    records.push(r_wilks);

    Ok(records)
}
