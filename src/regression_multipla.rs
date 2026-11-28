// Regressione lineare multipla (OLS) con QR di Householder: R^2, test F, errori standard classici e
// robusti HC3, coefficienti standardizzati, VIF e diagnostiche (leverage, distanza di Cook).
// Non modifica la regressione semplice esistente (regression.rs / linear.rs).
use crate::distributions::{fisher_f_p_value, student_t_quantile, student_t_two_tailed_p};
use crate::validation::finite;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

// Una colonna e' dipendente se, dopo aver tolto la parte spiegata dalle precedenti, resta meno di
// questa frazione della sua norma originale.
const TOL_RANGO: f64 = 1e-10;

struct Modello {
    k: usize,
    df: f64,
    beta: Vec<f64>,
    se: Vec<f64>,
    se_hc3: Vec<f64>,
    rss: f64,
    tss: f64,
    leverage: Vec<f64>,
    residui: Vec<f64>,
    adattati: Vec<f64>,
}

/// Prodotto di Householder su `colonne` (colonne del disegno, k vettori lunghi n).
/// Err(j) = la colonna j e' linearmente dipendente dalle precedenti.
fn adatta(colonne: &[Vec<f64>], y: &[f64], intercetta: bool) -> Result<Modello, usize> {
    let k = colonne.len();
    let n = y.len();
    let norme: Vec<f64> = colonne
        .iter()
        .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let mut a: Vec<Vec<f64>> = colonne.to_vec();
    let mut qty = y.to_vec();
    let mut diag = vec![0.0; k];
    for j in 0..k {
        let norma = a[j][j..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norma == 0.0 || norma <= TOL_RANGO * norme[j] {
            return Err(j);
        }
        let alpha = if a[j][j] > 0.0 { -norma } else { norma };
        let mut v: Vec<f64> = a[j][j..].to_vec();
        v[0] -= alpha;
        let vn2: f64 = v.iter().map(|x| x * x).sum();
        if vn2 > 0.0 {
            for c in (j + 1)..k {
                let prodotto: f64 = v.iter().zip(&a[c][j..]).map(|(p, q)| p * q).sum();
                let f = 2.0 * prodotto / vn2;
                for (i, p) in v.iter().enumerate() {
                    a[c][j + i] -= f * p;
                }
            }
            let prodotto: f64 = v.iter().zip(&qty[j..]).map(|(p, q)| p * q).sum();
            let f = 2.0 * prodotto / vn2;
            for (i, p) in v.iter().enumerate() {
                qty[j + i] -= f * p;
            }
        }
        diag[j] = alpha;
    }
    // R[i][c] = a[c][i] per i < c, R[j][j] = diag[j].
    let r = |i: usize, c: usize| if i == c { diag[i] } else { a[c][i] };
    let mut beta = vec![0.0; k];
    for j in (0..k).rev() {
        let s: f64 = ((j + 1)..k).map(|c| r(j, c) * beta[c]).sum();
        beta[j] = (qty[j] - s) / diag[j];
    }
    let rss: f64 = qty[k..].iter().map(|v| v * v).sum();
    // Inversa triangolare R^{-1}.
    let mut rinv = vec![vec![0.0; k]; k];
    for c in 0..k {
        rinv[c][c] = 1.0 / diag[c];
        for i in (0..c).rev() {
            let s: f64 = ((i + 1)..=c).map(|l| r(i, l) * rinv[l][c]).sum();
            rinv[i][c] = -s / diag[i];
        }
    }
    // (X'X)^{-1} = R^{-1} R^{-T}
    let mut xtx_inv = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            xtx_inv[i][j] = (i.max(j)..k).map(|l| rinv[i][l] * rinv[j][l]).sum();
        }
    }
    let adattati: Vec<f64> = (0..n)
        .map(|i| (0..k).map(|j| beta[j] * colonne[j][i]).sum())
        .collect();
    let residui: Vec<f64> = y.iter().zip(&adattati).map(|(o, f)| o - f).collect();
    let df = (n - k) as f64;
    let sigma2 = rss / df;
    let se: Vec<f64> = (0..k).map(|j| (sigma2 * xtx_inv[j][j]).sqrt()).collect();
    // Leverage: h_i = || x_i R^{-1} ||^2
    let leverage: Vec<f64> = (0..n)
        .map(|i| {
            (0..k)
                .map(|j| {
                    let z: f64 = (0..=j).map(|l| colonne[l][i] * rinv[l][j]).sum();
                    z * z
                })
                .sum()
        })
        .collect();
    // HC3: (X'X)^{-1} X' diag(e^2 / (1-h)^2) X (X'X)^{-1}
    let hc3_valido = leverage.iter().all(|h| 1.0 - h > 1e-10);
    let se_hc3: Vec<f64> = if hc3_valido {
        let mut meat = vec![vec![0.0; k]; k];
        for i in 0..n {
            let w = (residui[i] / (1.0 - leverage[i])).powi(2);
            for p in 0..k {
                let wp = w * colonne[p][i];
                for q in p..k {
                    meat[p][q] += wp * colonne[q][i];
                }
            }
        }
        for p in 0..k {
            for q in 0..p {
                meat[p][q] = meat[q][p];
            }
        }
        let mut tmp = vec![vec![0.0; k]; k];
        for p in 0..k {
            for q in 0..k {
                tmp[p][q] = (0..k).map(|l| xtx_inv[p][l] * meat[l][q]).sum();
            }
        }
        (0..k)
            .map(|p| {
                (0..k)
                    .map(|q| tmp[p][q] * xtx_inv[q][p])
                    .sum::<f64>()
                    .max(0.0)
                    .sqrt()
            })
            .collect()
    } else {
        vec![f64::NAN; k]
    };
    let tss = if intercetta {
        let media = y.iter().sum::<f64>() / n as f64;
        y.iter().map(|v| (v - media).powi(2)).sum()
    } else {
        y.iter().map(|v| v * v).sum()
    };
    Ok(Modello {
        k,
        df,
        beta,
        se,
        se_hc3,
        rss,
        tss,
        leverage,
        residui,
        adattati,
    })
}

/// Inversa di una matrice piccola (Gauss-Jordan con pivot parziale); None se singolare.
fn inversa(mut m: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = m.len();
    let mut inv: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    for c in 0..n {
        let pivot = (c..n).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs()))?;
        if m[pivot][c].abs() < 1e-14 {
            return None;
        }
        m.swap(c, pivot);
        inv.swap(c, pivot);
        let d = m[c][c];
        for j in 0..n {
            m[c][j] /= d;
            inv[c][j] /= d;
        }
        for i in 0..n {
            if i != c {
                let f = m[i][c];
                if f != 0.0 {
                    for j in 0..n {
                        m[i][j] -= f * m[c][j];
                        inv[i][j] -= f * inv[c][j];
                    }
                }
            }
        }
    }
    Some(inv)
}

fn media(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn dev_std(v: &[f64]) -> f64 {
    let m = media(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

/// VIF di ogni predittore (diagonale dell'inversa della matrice di correlazione).
fn vif(predittori: &[Vec<f64>]) -> Vec<f64> {
    let p = predittori.len();
    if p == 1 {
        return vec![1.0];
    }
    let centrati: Vec<Vec<f64>> = predittori
        .iter()
        .map(|c| {
            let m = media(c);
            c.iter().map(|v| v - m).collect()
        })
        .collect();
    let s = |i: usize, j: usize| -> f64 {
        centrati[i]
            .iter()
            .zip(&centrati[j])
            .map(|(a, b)| a * b)
            .sum()
    };
    let corr: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| s(i, j) / (s(i, i) * s(j, j)).sqrt())
                .collect()
        })
        .collect();
    match inversa(corr) {
        Some(inv) => (0..p).map(|i| inv[i][i]).collect(),
        None => vec![f64::INFINITY; p],
    }
}

/// Regressione lineare multipla OLS. `x` e' una lista di colonne (un predittore per lista).
/// Restituisce statistiche globali, una riga per coefficiente (errori standard classici e HC3,
/// coefficienti standardizzati e VIF) e, con `diagnostica=True`, residui, valori adattati, leverage,
/// residui standardizzati e distanza di Cook.
#[pyfunction]
#[pyo3(signature=(y, x, nomi=None, intercetta=true, livello=0.95, diagnostica=false))]
pub fn regressione_multipla<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    nomi: Option<Vec<String>>,
    intercetta: bool,
    livello: f64,
    diagnostica: bool,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&y, "y")?;
    let n = y.len();
    let p = x.len();
    if p == 0 {
        return Err(PyValueError::new_err(
            "x must contain at least one predictor column.",
        ));
    }
    for (j, colonna) in x.iter().enumerate() {
        if colonna.len() != n {
            return Err(PyValueError::new_err(format!(
                "Predictor {} has {} values but y has {}.",
                j + 1,
                colonna.len(),
                n
            )));
        }
        finite(colonna, "x")?;
    }
    if !livello.is_finite() || livello <= 0.0 || livello >= 1.0 {
        return Err(PyValueError::new_err(
            "livello must be strictly between 0 and 1.",
        ));
    }
    let nomi_predittori = match nomi {
        Some(v) if v.len() == p => v,
        Some(_) => {
            return Err(PyValueError::new_err(
                "nomi must have one name per predictor.",
            ));
        }
        None => (1..=p).map(|j| format!("x{j}")).collect(),
    };
    let k = p + usize::from(intercetta);
    if n <= k {
        return Err(PyValueError::new_err(
            "Need more observations than estimated coefficients.",
        ));
    }
    let mut termini = Vec::with_capacity(k);
    let mut colonne: Vec<Vec<f64>> = Vec::with_capacity(k);
    if intercetta {
        termini.push("(Intercept)".to_string());
        colonne.push(vec![1.0; n]);
    }
    termini.extend(nomi_predittori.iter().cloned());
    colonne.extend(x.iter().cloned());
    let modello = py
        .detach(|| adatta(&colonne, &y, intercetta))
        .map_err(|j| {
            PyValueError::new_err(format!(
                "Predictors are collinear: '{}' is a linear combination of the previous terms.",
                termini[j]
            ))
        })?;
    if modello.tss <= 0.0 {
        return Err(PyValueError::new_err("The response has no variance."));
    }
    if modello.rss <= 0.0 {
        return Err(PyValueError::new_err(
            "Perfect fit: residual variance is zero.",
        ));
    }
    let df = modello.df;
    let sigma2 = modello.rss / df;
    let r2 = 1.0 - modello.rss / modello.tss;
    let (df_modello, fattore) = if intercetta {
        (p as f64, (n - 1) as f64)
    } else {
        (p as f64, n as f64)
    };
    let r2_adj = 1.0 - (1.0 - r2) * fattore / df;
    let f = (modello.tss - modello.rss) / df_modello / sigma2;
    let nf = n as f64;
    let log_lik = -0.5 * nf * ((2.0 * std::f64::consts::PI).ln() + (modello.rss / nf).ln() + 1.0);
    let parametri = (modello.k + 1) as f64;
    let t_critico = student_t_quantile(0.5 + livello / 2.0, df);
    let vif_valori = if intercetta && p >= 2 {
        vif(&x)
    } else if intercetta && p == 1 {
        vec![1.0]
    } else {
        vec![f64::NAN; p]
    };
    let sd_y = dev_std(&y);

    let out = PyDict::new(py);
    out.set_item("n", n)?;
    out.set_item("df_model", df_modello as usize)?;
    out.set_item("df_residual", df as usize)?;
    out.set_item("r_squared", r2)?;
    out.set_item("r_squared_adj", r2_adj)?;
    out.set_item("f", f)?;
    out.set_item("f_p_value", fisher_f_p_value(f, df_modello, df))?;
    out.set_item("sigma", sigma2.sqrt())?;
    out.set_item("rss", modello.rss)?;
    out.set_item("tss", modello.tss)?;
    out.set_item("log_likelihood", log_lik)?;
    out.set_item("aic", 2.0 * parametri - 2.0 * log_lik)?;
    out.set_item("bic", nf.ln() * parametri - 2.0 * log_lik)?;
    out.set_item("intercept", intercetta)?;
    out.set_item("conf_level", livello)?;
    out.set_item(
        "hc3_available",
        modello.se_hc3.iter().all(|v| v.is_finite()),
    )?;
    let righe = PyList::empty(py);
    let offset = usize::from(intercetta);
    for j in 0..k {
        let riga = PyDict::new(py);
        let (b, se, se3) = (modello.beta[j], modello.se[j], modello.se_hc3[j]);
        riga.set_item("term", &termini[j])?;
        riga.set_item("estimate", b)?;
        riga.set_item("se", se)?;
        riga.set_item("t", b / se)?;
        riga.set_item("p_value", student_t_two_tailed_p(b / se, df))?;
        riga.set_item("ci_lower", b - t_critico * se)?;
        riga.set_item("ci_upper", b + t_critico * se)?;
        riga.set_item("se_hc3", se3)?;
        riga.set_item("t_hc3", b / se3)?;
        riga.set_item("p_hc3", student_t_two_tailed_p(b / se3, df))?;
        riga.set_item("ci_lower_hc3", b - t_critico * se3)?;
        riga.set_item("ci_upper_hc3", b + t_critico * se3)?;
        if intercetta && j >= offset {
            riga.set_item("std_beta", b * dev_std(&x[j - offset]) / sd_y)?;
            riga.set_item("vif", vif_valori[j - offset])?;
        } else {
            riga.set_item("std_beta", f64::NAN)?;
            riga.set_item("vif", f64::NAN)?;
        }
        righe.append(riga)?;
    }
    out.set_item("coefficients", righe)?;
    if diagnostica {
        let sigma = sigma2.sqrt();
        let standardizzati: Vec<f64> = modello
            .residui
            .iter()
            .zip(&modello.leverage)
            .map(|(e, h)| e / (sigma * (1.0 - h).sqrt()))
            .collect();
        let cook: Vec<f64> = modello
            .residui
            .iter()
            .zip(&modello.leverage)
            .map(|(e, h)| e * e * h / (modello.k as f64 * sigma2 * (1.0 - h).powi(2)))
            .collect();
        out.set_item("residuals", modello.residui.clone())?;
        out.set_item("fitted", modello.adattati.clone())?;
        out.set_item("leverage", modello.leverage.clone())?;
        out.set_item("standardized_residuals", standardizzati)?;
        out.set_item("cooks_distance", cook)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retta_esatta_piu_rumore() {
        // y = 1 + 2x con un residuo alternato: i coefficienti devono essere vicini a (1, 2).
        let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| 1.0 + 2.0 * v + if i % 2 == 0 { 0.1 } else { -0.1 })
            .collect();
        let m = adatta(&[vec![1.0; 20], x], &y, true).unwrap();
        assert!((m.beta[0] - 1.0).abs() < 0.2 && (m.beta[1] - 2.0).abs() < 0.02);
        // La somma dei leverage e' il numero di coefficienti.
        assert!((m.leverage.iter().sum::<f64>() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn colonne_collineari_rilevate() {
        let a: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let b: Vec<f64> = a.iter().map(|v| 3.0 * v).collect();
        let y: Vec<f64> = (0..10).map(|i| (i * i) as f64).collect();
        assert_eq!(adatta(&[vec![1.0; 10], a, b], &y, true).err(), Some(2));
    }

    #[test]
    fn inversa_piccola() {
        let inv = inversa(vec![vec![4.0, 7.0], vec![2.0, 6.0]]).unwrap();
        assert!((inv[0][0] - 0.6).abs() < 1e-14 && (inv[0][1] + 0.7).abs() < 1e-14);
    }
}
