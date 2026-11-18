// src/anova.rs
// ANOVA e ANCOVA robuste ad alte prestazioni in puro Rust.

use crate::distributions::{chi_squared_p_value, fisher_f_p_value, student_t_quantile};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

/// Raggruppa i dati numerici Y in base ai livelli categorici del gruppo
fn raggruppa_dati(
    y: &[f64],
    gruppi: &[String],
) -> Result<BTreeMap<String, Vec<f64>>, &'static str> {
    if y.len() != gruppi.len() {
        return Err("I vettori Y e Gruppo devono avere la stessa lunghezza.");
    }
    let mut mappa: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (&val, grp) in y.iter().zip(gruppi.iter()) {
        let g = grp.trim();
        if val.is_finite() && !g.is_empty() {
            mappa.entry(g.to_string()).or_default().push(val);
        }
    }
    // Rimuove eventuali gruppi spuri con meno di 2 osservazioni invece di andare in crash
    if mappa.values().any(|v| v.len() < 2) {
        return Err("Each observed group must have at least two complete observations.");
    }
    if mappa.len() < 2 {
        return Err("Servono almeno 2 gruppi distinti, ciascuno con almeno 2 osservazioni valide.");
    }
    Ok(mappa)
}

/// ANOVA ad una via: Classica (Fisher), Welch (Eteroschedastica robusta) e Kruskal-Wallis
pub fn anova_robusta_impl<'py>(
    py: Python<'py>,
    y: &[f64],
    gruppi: &[String],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mappa = raggruppa_dati(y, gruppi).map_err(|e| PyValueError::new_err(e))?;
    let k = mappa.len();
    let k_f = k as f64;

    let mut n_tot = 0;
    let mut sum_tot = 0.0;
    let mut gruppi_info = Vec::new();

    for (nome, vals) in &mappa {
        let n_i = vals.len();
        let n_i_f = n_i as f64;
        let sum_i: f64 = vals.iter().sum();
        let mean_i = sum_i / n_i_f;
        let var_i = vals.iter().map(|&x| (x - mean_i).powi(2)).sum::<f64>() / (n_i_f - 1.0);

        n_tot += n_i;
        sum_tot += sum_i;
        gruppi_info.push((nome.clone(), n_i, mean_i, var_i, vals.clone()));
    }

    if gruppi_info
        .iter()
        .any(|(_, _, _, v, _)| !v.is_finite() || *v <= 0.0)
    {
        return Err(PyValueError::new_err(
            "Welch ANOVA requires positive finite variance in every group.",
        ));
    }
    let n_tot_f = n_tot as f64;
    let grand_mean = sum_tot / n_tot_f;

    // 1. ANOVA Classica
    let mut ss_between = 0.0;
    let mut ss_within = 0.0;

    for (_, n_i, mean_i, var_i, _vals) in &gruppi_info {
        ss_between += (*n_i as f64) * (mean_i - grand_mean).powi(2);
        ss_within += (*n_i as f64 - 1.0) * var_i;
    }

    let df_between = k_f - 1.0;
    let df_within = n_tot_f - k_f;
    let ms_between = ss_between / df_between;
    let ms_within = ss_within / df_within;
    let f_classic = ms_between / ms_within;
    let p_classic = fisher_f_p_value(f_classic, df_between, df_within);
    let ss_total = ss_between + ss_within;
    let eta_sq = ss_between / ss_total;
    let omega_sq = (ss_between - df_between * ms_within) / (ss_total + ms_within);

    // 2. Welch's ANOVA (robusta all'eteroschedasticità)
    let mut w_sum = 0.0;
    let mut w_mean_sum = 0.0;
    let mut weights = Vec::new();

    for (_, n_i, mean_i, var_i, _) in &gruppi_info {
        let w_i = (*n_i as f64) / var_i;
        weights.push(w_i);
        w_sum += w_i;
        w_mean_sum += w_i * mean_i;
    }
    let welch_grand_mean = w_mean_sum / w_sum;

    let mut num_welch = 0.0;
    let mut denom_welch_term = 0.0;

    for (idx, (_, n_i, mean_i, _, _)) in gruppi_info.iter().enumerate() {
        let w_i = weights[idx];
        num_welch += w_i * (mean_i - welch_grand_mean).powi(2);
        let n_minus_1 = (*n_i as f64) - 1.0;
        denom_welch_term += (1.0 - w_i / w_sum).powi(2) / n_minus_1;
    }

    let f_welch = (num_welch / (k_f - 1.0))
        / (1.0 + (2.0 * (k_f - 2.0) / (k_f * k_f - 1.0)) * denom_welch_term);
    let df_welch1 = k_f - 1.0;
    let df_welch2 = (k_f * k_f - 1.0) / (3.0 * denom_welch_term);
    let p_welch = fisher_f_p_value(f_welch, df_welch1, df_welch2);

    // 3. Kruskal-Wallis Non Parametrico
    let mut tutti: Vec<(f64, usize)> = Vec::with_capacity(n_tot);
    for (idx, (_, _, _, _, vals)) in gruppi_info.iter().enumerate() {
        for &v in vals {
            tutti.push((v, idx));
        }
    }
    tutti.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut group_rank_sum = vec![0.0; k];
    let mut i = 0;
    let mut tie_correction = 0.0;

    while i < n_tot {
        let mut j = i;
        while j < n_tot - 1 && tutti[j].0 == tutti[j + 1].0 {
            j += 1;
        }
        let t_len = (j - i + 1) as f64;
        if t_len > 1.0 {
            tie_correction += t_len.powi(3) - t_len;
        }
        let mid_rank = (i + j + 2) as f64 / 2.0;
        for m in i..=j {
            group_rank_sum[tutti[m].1] += mid_rank;
        }
        i = j + 1;
    }

    let c_kw = 12.0 / (n_tot_f * (n_tot_f + 1.0));
    let mut sum_r2_over_n = 0.0;
    for (idx, (_, n_i, _, _, _)) in gruppi_info.iter().enumerate() {
        sum_r2_over_n += group_rank_sum[idx].powi(2) / (*n_i as f64);
    }
    let h_raw = c_kw * sum_r2_over_n - 3.0 * (n_tot_f + 1.0);
    let tie_factor = 1.0 - tie_correction / (n_tot_f.powi(3) - n_tot_f);
    let h_stat = if tie_factor > 0.0 {
        (h_raw / tie_factor).max(0.0)
    } else {
        h_raw
    };
    let df_kw = k_f - 1.0;
    let p_kw = chi_squared_p_value(h_stat, df_kw);

    // Costruzione righe di output
    let mut righe = Vec::new();

    let r_classic = PyDict::new(py);
    r_classic.set_item("Metodo", "ANOVA Classica (Fisher)")?;
    r_classic.set_item("Statistica", f_classic)?;
    r_classic.set_item("df1", df_between)?;
    r_classic.set_item("df2", df_within)?;
    r_classic.set_item("p_value", p_classic)?;
    r_classic.set_item("Eta_Sq", eta_sq)?;
    r_classic.set_item("Omega_Sq", omega_sq.max(0.0))?;
    righe.push(r_classic);

    let r_welch = PyDict::new(py);
    r_welch.set_item("Metodo", "Welch's ANOVA (Robusta Eteroschedastica)")?;
    r_welch.set_item("Statistica", f_welch)?;
    r_welch.set_item("df1", df_welch1)?;
    r_welch.set_item("df2", df_welch2)?;
    r_welch.set_item("p_value", p_welch)?;
    r_welch.set_item("Eta_Sq", eta_sq)?;
    r_welch.set_item("Omega_Sq", omega_sq.max(0.0))?;
    righe.push(r_welch);

    let r_kw = PyDict::new(py);
    r_kw.set_item("Metodo", "Kruskal-Wallis (Non Parametrico)")?;
    r_kw.set_item("Statistica", h_stat)?;
    r_kw.set_item("df1", df_kw)?;
    r_kw.set_item("df2", f64::NAN)?;
    r_kw.set_item("p_value", p_kw)?;
    r_kw.set_item("Eta_Sq", h_stat / (n_tot_f - 1.0))?;
    r_kw.set_item("Omega_Sq", f64::NAN)?;
    righe.push(r_kw);

    Ok(righe)
}

/// ANCOVA robusta: confronto tra gruppi con controllo per covariata continua
pub fn ancova_robusta_impl<'py>(
    py: Python<'py>,
    y: &[f64],
    gruppi: &[String],
    covariata: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let n = y.len();
    if n != gruppi.len() || n != covariata.len() {
        return Err(PyValueError::new_err(
            "Tutti i vettori (Y, Gruppo, Covariata) devono avere la stessa lunghezza.",
        ));
    }

    // Filtraggio casi completi
    let mut casi = Vec::new();
    let mut mappa_grp: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    for i in 0..n {
        let yi = y[i];
        let xi = covariata[i];
        let gi = gruppi[i].trim();
        if yi.is_finite() && xi.is_finite() && !gi.is_empty() {
            casi.push((gi.to_string(), yi, xi));
            mappa_grp.entry(gi.to_string()).or_default().push((yi, xi));
        }
    }

    if mappa_grp.values().any(|v| v.len() < 2) {
        return Err(PyValueError::new_err(
            "Each ANCOVA group must have at least two complete observations.",
        ));
    }
    let n_casi = casi.len();
    let k = mappa_grp.len();
    if k < 2 || n_casi < k + 2 {
        return Err(PyValueError::new_err(
            "Servono almeno 2 gruppi distinti con almeno 2 casi ciascuno per l'ANCOVA.",
        ));
    }

    let n_f = n_casi as f64;
    let k_f = k as f64;

    // Medie generali
    let y_grand = casi.iter().map(|c| c.1).sum::<f64>() / n_f;
    let x_grand = casi.iter().map(|c| c.2).sum::<f64>() / n_f;

    // Calcolo somme di quadrati e prodotti incrociati pooled within-group
    let mut ss_xx_within = 0.0;
    let mut ss_yy_within = 0.0;
    let mut ss_xy_within = 0.0;

    let mut ss_yy_total = 0.0;
    let mut ss_xx_total = 0.0;
    let mut ss_xy_total = 0.0;

    for c in &casi {
        let dy = c.1 - y_grand;
        let dx = c.2 - x_grand;
        ss_yy_total += dy * dy;
        ss_xx_total += dx * dx;
        ss_xy_total += dy * dx;
    }

    let mut gruppi_info = Vec::new();
    for (nome, coppie) in &mappa_grp {
        let n_i = coppie.len() as f64;
        let my = coppie.iter().map(|p| p.0).sum::<f64>() / n_i;
        let mx = coppie.iter().map(|p| p.1).sum::<f64>() / n_i;

        for &(yi, xi) in coppie {
            let dy = yi - my;
            let dx = xi - mx;
            ss_yy_within += dy * dy;
            ss_xx_within += dx * dx;
            ss_xy_within += dy * dx;
        }

        gruppi_info.push((nome.clone(), coppie.len(), my, mx));
    }

    if ss_xx_within <= 0.0 {
        return Err(PyValueError::new_err(
            "La covariata ha varianza within-group nulla.",
        ));
    }

    // Pendenza pooled within-group
    let beta_pooled = ss_xy_within / ss_xx_within;

    // Somma dei quadrati residua modello pieno (Gruppo + Covariata)
    let ss_error_full = (ss_yy_within - (ss_xy_within * ss_xy_within) / ss_xx_within).max(0.0);
    if !ss_error_full.is_finite() || ss_error_full <= f64::EPSILON * ss_yy_within {
        return Err(PyValueError::new_err(
            "ANCOVA requires positive residual variance.",
        ));
    }
    let df_error = n_f - k_f - 1.0;
    let ms_error = ss_error_full / df_error;

    // Modello ridotto (solo Covariata): SS residua
    let _beta_reduced = ss_xy_total / ss_xx_total;
    let ss_error_reduced = ss_yy_total - (ss_xy_total * ss_xy_total) / ss_xx_total;

    // Effetto Gruppo corretto per la covariata
    let ss_group_adj = (ss_error_reduced - ss_error_full).max(0.0);
    let df_group = k_f - 1.0;
    let ms_group_adj = ss_group_adj / df_group;
    let f_group = ms_group_adj / ms_error;
    let p_group = fisher_f_p_value(f_group, df_group, df_error);
    let partial_eta_sq = ss_group_adj / (ss_group_adj + ss_error_full);

    // Effetto Covariata
    let ss_cov = (ss_xy_within * ss_xy_within) / ss_xx_within;
    let f_cov = ss_cov / ms_error;
    let p_cov = fisher_f_p_value(f_cov, 1.0, df_error);

    // Medie stimate aggiustate (Estimated Marginal Means)
    let t_crit = student_t_quantile(0.975, df_error);
    let mut medie_aggiustate = Vec::new();

    for (nome, n_i, my, mx) in &gruppi_info {
        let adj_mean = my - beta_pooled * (mx - x_grand);
        let n_i_f = *n_i as f64;
        let se_adj = (ms_error * (1.0 / n_i_f + (mx - x_grand).powi(2) / ss_xx_within)).sqrt();
        let ci_lo = adj_mean - t_crit * se_adj;
        let ci_hi = adj_mean + t_crit * se_adj;

        let dict_g = PyDict::new(py);
        dict_g.set_item("Gruppo", nome)?;
        dict_g.set_item("N", *n_i)?;
        dict_g.set_item("Media_Osservata", *my)?;
        dict_g.set_item("Media_Aggiustata", adj_mean)?;
        dict_g.set_item("SE_Aggiustata", se_adj)?;
        dict_g.set_item("CI_95_Lower", ci_lo)?;
        dict_g.set_item("CI_95_Upper", ci_hi)?;
        medie_aggiustate.push(dict_g);
    }

    // Risultato complessivo ANCOVA
    let dict = PyDict::new(py);
    dict.set_item("N", n_casi)?;
    dict.set_item("Covariata_Grand_Mean", x_grand)?;
    dict.set_item("Pendenza_Pooled", beta_pooled)?;

    // Tabella effetti
    let mut effetti = Vec::new();

    let eff_grp = PyDict::new(py);
    eff_grp.set_item("Effetto", "Gruppo (Aggiustato)")?;
    eff_grp.set_item("SS", ss_group_adj)?;
    eff_grp.set_item("df", df_group)?;
    eff_grp.set_item("MS", ms_group_adj)?;
    eff_grp.set_item("F", f_group)?;
    eff_grp.set_item("p_value", p_group)?;
    eff_grp.set_item("Partial_Eta_Sq", partial_eta_sq)?;
    effetti.push(eff_grp);

    let eff_cov = PyDict::new(py);
    eff_cov.set_item("Effetto", "Covariata")?;
    eff_cov.set_item("SS", ss_cov)?;
    eff_cov.set_item("df", 1)?;
    eff_cov.set_item("MS", ss_cov)?;
    eff_cov.set_item("F", f_cov)?;
    eff_cov.set_item("p_value", p_cov)?;
    eff_cov.set_item("Partial_Eta_Sq", ss_cov / (ss_cov + ss_error_full))?;
    effetti.push(eff_cov);

    let eff_err = PyDict::new(py);
    eff_err.set_item("Effetto", "Errore Residuo")?;
    eff_err.set_item("SS", ss_error_full)?;
    eff_err.set_item("df", df_error)?;
    eff_err.set_item("MS", ms_error)?;
    eff_err.set_item("F", f64::NAN)?;
    eff_err.set_item("p_value", f64::NAN)?;
    eff_err.set_item("Partial_Eta_Sq", f64::NAN)?;
    effetti.push(eff_err);

    dict.set_item("Effetti", effetti)?;
    dict.set_item("Medie_Aggiustate", medie_aggiustate)?;

    Ok(dict)
}
