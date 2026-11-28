// src/descriptives.rs
// Calcoli statistici descrittivi univariati robusti e ad alte prestazioni.

use crate::distributions::student_t_quantile;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

/// Calcola i quantili di una serie con il metodo lineare standard R/NumPy (Hyndman & Fan Tipo 7)
pub fn calcola_quantili_f64(mut ordinati: Vec<f64>, probabilites: &[f64]) -> Vec<f64> {
    ordinati.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    calcola_quantili_ordinati(&ordinati, probabilites)
}

pub fn calcola_quantili_ordinati(ordinati: &[f64], probabilites: &[f64]) -> Vec<f64> {
    let n = ordinati.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![ordinati[0]; probabilites.len()];
    }

    probabilites
        .iter()
        .map(|&p| {
            let p_clamped = p.clamp(0.0, 1.0);
            let index = (n - 1) as f64 * p_clamped;
            let lo = index.floor() as usize;
            let hi = index.ceil() as usize;
            let weight = index - lo as f64;
            ordinati[lo] * (1.0 - weight) + ordinati[hi] * weight
        })
        .collect()
}

/// Calcolo descrittive univariata complete
pub fn descrittive_univariate<'py>(py: Python<'py>, dati: &[f64]) -> PyResult<Bound<'py, PyDict>> {
    crate::validation::finite(dati, "dati")?;
    let n = dati.len();
    if n < 2 {
        return Err(PyValueError::new_err(
            "At least 2 valid observations are required for descriptive statistics.",
        ));
    }

    let n_f = n as f64;

    // Passaggio 1: Media e min/max
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;

    for &x in dati {
        if x < min_val {
            min_val = x;
        }
        if x > max_val {
            max_val = x;
        }
    }
    let media = crate::validation::mean(dati);

    // Passaggio 2: Scarti e momenti centrali M2, M3, M4 (algoritmo a due passaggi numericamente stabile)
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;

    for &x in dati {
        let diff = x - media;
        let diff2 = diff * diff;
        m2 += diff2;
        m3 += diff2 * diff;
        m4 += diff2 * diff2;
    }

    // Varianza e Deviazione Standard campionaria (n - 1)
    let varianza = m2 / (n_f - 1.0);
    let dev_std = varianza.sqrt();
    let errore_std = dev_std / n_f.sqrt();

    // Asimmetria (Skewness) campionaria corretta (Fisher-Pearson g1)
    let skewness = if n >= 3 && varianza > 0.0 {
        let factor = (n_f * (n_f - 1.0)).sqrt() / (n_f - 2.0);
        let g1_raw = (m3 / n_f) / (m2 / n_f).powf(1.5);
        factor * g1_raw
    } else {
        f64::NAN
    };

    // Curtosi in eccesso campionaria corretta (Fisher g2, normale = 0)
    let kurtosis = if n >= 4 && varianza > 0.0 {
        let m2_per_n = m2 / n_f;
        let g2_raw = (m4 / n_f) / (m2_per_n * m2_per_n) - 3.0;
        let c1 = (n_f - 1.0) / ((n_f - 2.0) * (n_f - 3.0));
        let c2 = (n_f + 1.0) * g2_raw + 6.0;
        c1 * c2
    } else {
        f64::NAN
    };

    if !varianza.is_finite() {
        return Err(PyValueError::new_err("Variance exceeds finite range."));
    }

    // Quantili (Mediana, Q1, Q3, IQR)
    let mut ordinati = dati.to_vec();
    ordinati.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = calcola_quantili_ordinati(&ordinati, &[0.25, 0.50, 0.75]);
    let q1 = q[0];
    let mediana = q[1];
    let q3 = q[2];
    let iqr = q3 - q1;

    // Median Absolute Deviation (MAD)
    let deviazioni_assolute: Vec<f64> = ordinati.iter().map(|&x| (x - mediana).abs()).collect();
    let mad_quantiles = calcola_quantili_f64(deviazioni_assolute, &[0.50]);
    let mad = mad_quantiles[0] * 1.4826; // Costante di consistenza per la normale

    // Intervallo di Confidenza al 95% per la media (Student t)
    let df = n_f - 1.0;
    let t_critico = student_t_quantile(0.975, df);
    let ci_margin = t_critico * errore_std;
    let ci_95_lower = media - ci_margin;
    let ci_95_upper = media + ci_margin;

    // Costruzione del dizionario Python
    let dict = PyDict::new(py);
    dict.set_item("n", n)?;
    dict.set_item("media", media)?;
    dict.set_item("mediana", mediana)?;
    dict.set_item("dev_std", dev_std)?;
    dict.set_item("errore_std", errore_std)?;
    dict.set_item("varianza", varianza)?;
    dict.set_item("min", min_val)?;
    dict.set_item("max", max_val)?;
    dict.set_item("q1", q1)?;
    dict.set_item("q3", q3)?;
    dict.set_item("iqr", iqr)?;
    dict.set_item("mad", mad)?;
    dict.set_item(
        "skewness",
        if skewness.is_finite() {
            Some(skewness)
        } else {
            None
        },
    )?;
    dict.set_item(
        "kurtosis",
        if kurtosis.is_finite() {
            Some(kurtosis)
        } else {
            None
        },
    )?;
    dict.set_item("ci_95_lower", ci_95_lower)?;
    dict.set_item("ci_95_upper", ci_95_upper)?;

    Ok(dict)
}

/// Calcolo delle frequenze per valori categorici (stringhe)
pub fn frequenze_categoriche<'py>(
    py: Python<'py>,
    valori: &[String],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut conteggi: BTreeMap<String, usize> = BTreeMap::new();
    let mut totale = 0;

    for val in valori {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            *conteggi.entry(trimmed.to_string()).or_insert(0) += 1;
            totale += 1;
        }
    }

    if totale == 0 {
        return Ok(vec![]);
    }

    let mut records = Vec::new();
    let mut cumulata = 0;

    for (livello, count) in conteggi {
        cumulata += count;
        let pct = (count as f64 / totale as f64) * 100.0;
        let pct_cum = (cumulata as f64 / totale as f64) * 100.0;

        let r = PyDict::new(py);
        r.set_item("Livello", livello)?;
        r.set_item("Frequenza", count)?;
        r.set_item("Percentuale", pct)?;
        r.set_item("Perc_Cumulata", pct_cum)?;
        records.push(r);
    }

    Ok(records)
}
