// src/correlation.rs
// Analisi bivariata e matrici di correlazione (Pearson & Spearman con p-value analitici).

use crate::distributions::student_t_two_tailed_p;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

/// Calcola i ranghi medi (con gestione esatta dei parimeriti / ties)
pub(crate) fn calcola_ranghi(dati: &[f64]) -> Vec<f64> {
    let n = dati.len();
    let mut indicizzati: Vec<(usize, f64)> = dati.iter().copied().enumerate().collect();
    indicizzati.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut ranghi = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n - 1 && indicizzati[j].1 == indicizzati[j + 1].1 {
            j += 1;
        }
        // Assegna il rango medio al gruppo di parimeriti
        let rango_medio = (i + j + 2) as f64 / 2.0;
        for k in i..=j {
            ranghi[indicizzati[k].0] = rango_medio;
        }
        i = j + 1;
    }
    ranghi
}

/// Calcolo Pearson bivariato grezzo (r, n)
fn pearson_raw(x: &[f64], y: &[f64]) -> Result<(f64, usize), &'static str> {
    if x.len() != y.len() {
        return Err("I due vettori devono avere la stessa lunghezza.");
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(
            "Correlation inputs must be finite; use the pairwise matrix for missing values.",
        );
    }
    let n = x.len();
    if n < 3 {
        return Err("Servono almeno 3 osservazioni per la correlazione con p-value.");
    }

    fn centered_scaled(values: &[f64]) -> Vec<f64> {
        let mut shifted: Vec<f64> = values.iter().map(|v| v - values[0]).collect();
        if shifted.iter().any(|v| !v.is_finite()) {
            let scale = values.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            shifted = values.iter().map(|v| v / scale).collect();
        }
        let scale = shifted.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        if scale > 0.0 {
            for v in &mut shifted {
                *v /= scale;
            }
        }
        shifted
    }
    let xs = centered_scaled(x);
    let ys = centered_scaled(y);
    let mx = crate::validation::mean(&xs);
    let my = crate::validation::mean(&ys);

    let mut num = 0.0;
    let mut den_x = 0.0;
    let mut den_y = 0.0;

    for (&xi, &yi) in xs.iter().zip(ys.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        num += dx * dy;
        den_x += dx * dx;
        den_y += dy * dy;
    }

    let den = den_x.sqrt() * den_y.sqrt();
    if den == 0.0 {
        return Err("Varianza nulla in una delle variabili.");
    }

    let r = (num / den).clamp(-1.0, 1.0);
    Ok((r, n))
}

/// Correlazione di Pearson con test d'ipotesi, p-value analitico e CI 95%
pub fn pearson_completa<'py>(
    py: Python<'py>,
    x: &[f64],
    y: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let (r, n) = pearson_raw(x, y).map_err(|e| PyValueError::new_err(e))?;
    let df = (n - 2) as f64;

    // Statistica t e p-value
    let t_stat = if r.abs() < 1.0 {
        r * (df / (1.0 - r * r)).sqrt()
    } else {
        if r > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    };

    let p_value = if t_stat.is_finite() {
        student_t_two_tailed_p(t_stat.abs(), df)
    } else {
        0.0
    };

    // Intervallo di confidenza 95% con trasformazione Z di Fisher
    let (ci_95_lower, ci_95_upper) = if n <= 3 {
        (-1.0, 1.0)
    } else if r.abs() == 1.0 {
        (r, r)
    } else {
        let z = r.atanh();
        let margin = 1.959963984540054 / ((n - 3) as f64).sqrt();
        ((z - margin).tanh(), (z + margin).tanh())
    };

    let dict = PyDict::new(py);
    dict.set_item("r", r)?;
    dict.set_item("n", n)?;
    dict.set_item("df", n - 2)?;
    dict.set_item("t_stat", t_stat)?;
    dict.set_item("p_value", p_value)?;
    dict.set_item("ci_95_lower", ci_95_lower)?;
    dict.set_item("ci_95_upper", ci_95_upper)?;
    Ok(dict)
}

/// Correlazione dei ranghi di Spearman
pub fn spearman_completa<'py>(
    py: Python<'py>,
    x: &[f64],
    y: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    if x.len() != y.len() {
        return Err(PyValueError::new_err(
            "I due vettori devono avere la stessa lunghezza.",
        ));
    }
    crate::validation::finite(x, "x")?;
    crate::validation::finite(y, "y")?;
    let rx = calcola_ranghi(x);
    let ry = calcola_ranghi(y);

    let (rho, n) = pearson_raw(&rx, &ry).map_err(|e| PyValueError::new_err(e))?;
    let df = (n - 2) as f64;
    let t_stat = if rho.abs() < 1.0 {
        rho * (df / (1.0 - rho * rho)).sqrt()
    } else {
        if rho > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    };

    let p_value = if t_stat.is_finite() {
        student_t_two_tailed_p(t_stat.abs(), df)
    } else {
        0.0
    };

    let dict = PyDict::new(py);
    dict.set_item("rho", rho)?;
    dict.set_item("n", n)?;
    dict.set_item("df", n - 2)?;
    dict.set_item("t_stat", t_stat)?;
    dict.set_item("p_value", p_value)?;
    Ok(dict)
}

/// Matrice di correlazione multi-variabile a coppie
pub fn matrice_correlazione<'py>(
    py: Python<'py>,
    colonne: HashMap<String, Vec<f64>>,
    metodo: &str,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let method = metodo.to_lowercase();
    if method != "pearson" && method != "spearman" {
        return Err(PyValueError::new_err("metodo must be pearson or spearman."));
    }
    if let Some(first) = colonne.values().next() {
        if colonne.values().any(|v| v.len() != first.len()) {
            return Err(PyValueError::new_err(
                "Correlation columns must preserve equal row counts.",
            ));
        }
    }
    let mut nomi: Vec<String> = colonne.keys().cloned().collect();
    nomi.sort();

    let mut righe = Vec::new();

    for i in 0..nomi.len() {
        for j in (i + 1)..nomi.len() {
            let nome_x = &nomi[i];
            let nome_y = &nomi[j];
            let vx = &colonne[nome_x];
            let vy = &colonne[nome_y];

            // Filtro coppie complete (pairwise deletion)
            let mut x_clean = Vec::new();
            let mut y_clean = Vec::new();
            for (&a, &b) in vx.iter().zip(vy.iter()) {
                if a.is_finite() && b.is_finite() {
                    x_clean.push(a);
                    y_clean.push(b);
                }
            }

            if x_clean.len() >= 3 {
                let res = if metodo.to_lowercase() == "spearman" {
                    spearman_completa(py, &x_clean, &y_clean)?
                } else {
                    pearson_completa(py, &x_clean, &y_clean)?
                };

                let item = PyDict::new(py);
                item.set_item("Variabile_1", nome_x)?;
                item.set_item("Variabile_2", nome_y)?;
                item.set_item(
                    "Metodo",
                    if metodo.to_lowercase() == "spearman" {
                        "Spearman"
                    } else {
                        "Pearson"
                    },
                )?;
                item.set_item("n", x_clean.len())?;
                if metodo.to_lowercase() == "spearman" {
                    item.set_item("Correlazione", res.get_item("rho")?.unwrap())?;
                } else {
                    item.set_item("Correlazione", res.get_item("r")?.unwrap())?;
                }
                item.set_item("t_stat", res.get_item("t_stat")?.unwrap())?;
                item.set_item("df", res.get_item("df")?.unwrap())?;
                item.set_item("p_value", res.get_item("p_value")?.unwrap())?;

                righe.push(item);
            }
        }
    }

    Ok(righe)
}
