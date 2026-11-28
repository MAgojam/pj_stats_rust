// Test dei presupposti: Shapiro-Wilk (normalita') e Levene / Brown-Forsythe (omogeneita' delle varianze).
use crate::distributions::{fisher_f_p_value, normal_cdf, normal_quantile};
use crate::validation::{compensated_sum, finite, mean};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::f64::consts::PI;

fn shapiro_wilk_core(dati: &[f64]) -> PyResult<(f64, f64)> {
    let n = dati.len();
    if !(3..=5000).contains(&n) {
        return Err(PyValueError::new_err(
            "Shapiro-Wilk test requires between 3 and 5000 observations.",
        ));
    }
    let mut x = dati.to_vec();
    x.sort_by(|a, b| a.total_cmp(b));
    let rng = x[n - 1] - x[0];
    if rng <= 0.0 {
        return Err(PyValueError::new_err(
            "All observations are identical; Shapiro-Wilk is undefined.",
        ));
    }

    let nf = n as f64;
    let m: Vec<f64> = (1..=n)
        .map(|i| normal_quantile((i as f64 - 0.375) / (nf + 0.25)))
        .collect();
    let m_ss = compensated_sum(m.iter().map(|v| v * v));
    let m_norm = m_ss.sqrt();

    let mut a = vec![0.0; n];
    if n == 3 {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        a[0] = -s;
        a[1] = 0.0;
        a[2] = s;
    } else {
        let u = 1.0 / nf.sqrt();
        let poly = |c: [f64; 6], base: f64| -> f64 {
            base + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))))
        };
        let an = poly(
            [0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056],
            m[n - 1] / m_norm,
        );
        a[n - 1] = an;
        a[0] = -an;

        if n <= 5 {
            let phi = (m_ss - 2.0 * m[n - 1].powi(2)) / (1.0 - 2.0 * an * an);
            let s_phi = phi.sqrt();
            for i in 1..(n - 1) {
                a[i] = m[i] / s_phi;
            }
        } else {
            let an1 = poly(
                [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633],
                m[n - 2] / m_norm,
            );
            a[n - 2] = an1;
            a[1] = -an1;
            let phi = (m_ss - 2.0 * m[n - 1].powi(2) - 2.0 * m[n - 2].powi(2))
                / (1.0 - 2.0 * an * an - 2.0 * an1 * an1);
            let s_phi = phi.sqrt();
            for i in 2..(n - 2) {
                a[i] = m[i] / s_phi;
            }
        }
    }

    let media = mean(&x);
    let ss_x = compensated_sum(x.iter().map(|v| {
        let d = v - media;
        d * d
    }));
    if ss_x <= 0.0 {
        return Err(PyValueError::new_err(
            "Sample variance is zero; Shapiro-Wilk is undefined.",
        ));
    }
    let num = compensated_sum(a.iter().zip(&x).map(|(ai, xi)| ai * (xi - media)));
    let w = (num * num / ss_x).clamp(0.0, 1.0);

    let p = if n == 3 {
        let p3 = 1.0 - (6.0 / PI) * (w.sqrt().clamp(-1.0, 1.0).asin() - (0.75_f64).sqrt().asin());
        p3.clamp(0.0, 1.0)
    } else if n <= 11 {
        let gamma = 0.459 * nf - 2.273;
        let log_1_w = (1.0 - w).max(f64::MIN_POSITIVE).ln();
        if log_1_w >= gamma {
            1e-16
        } else {
            let y = -(gamma - log_1_w).ln();
            let mu = -0.0006714 * nf.powi(3) + 0.025054 * nf.powi(2) - 0.39978 * nf + 0.5440;
            let sigma =
                (-0.0020322 * nf.powi(3) + 0.062767 * nf.powi(2) - 0.77857 * nf + 1.3822).exp();
            (1.0 - normal_cdf((y - mu) / sigma)).clamp(0.0, 1.0)
        }
    } else {
        let ln_n = nf.ln();
        let y = (1.0 - w).max(f64::MIN_POSITIVE).ln();
        let mu = 0.0038915 * ln_n.powi(3) - 0.083751 * ln_n.powi(2) - 0.31082 * ln_n - 1.5861;
        let sigma = (0.0030302 * ln_n.powi(2) - 0.082676 * ln_n - 0.4803).exp();
        (1.0 - normal_cdf((y - mu) / sigma)).clamp(0.0, 1.0)
    };

    Ok((w, p))
}

/// Test di normalita' di Shapiro-Wilk (algoritmo AS R94 di Royston, 3 <= n <= 5000).
#[pyfunction]
pub fn shapiro_wilk<'py>(py: Python<'py>, dati: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
    finite(&dati, "dati")?;
    let n = dati.len();
    let (w, p) = py.detach(|| shapiro_wilk_core(&dati))?;
    let out = PyDict::new(py);
    out.set_item("statistic", w)?;
    out.set_item("p_value", p)?;
    out.set_item("n", n)?;
    out.set_item("method", "Shapiro-Wilk normality test")?;
    Ok(out)
}

fn mediana(ordinati: &[f64]) -> f64 {
    let n = ordinati.len();
    if n % 2 == 1 {
        ordinati[n / 2]
    } else {
        0.5 * (ordinati[n / 2 - 1] + ordinati[n / 2])
    }
}

fn media_troncata_10(ordinati: &[f64]) -> f64 {
    let n = ordinati.len();
    let cut = (0.10 * n as f64).floor() as usize;
    let slice = if 2 * cut < n {
        &ordinati[cut..(n - cut)]
    } else {
        ordinati
    };
    mean(slice)
}

/// Test di Levene / Brown-Forsythe per l'omogeneita' delle varianze tra k >= 2 gruppi.
/// `centro`: "median" (Brown-Forsythe, default), "mean" (Levene classico), "trimmed" (media troncata 10%).
#[pyfunction]
#[pyo3(signature=(gruppi, centro="median"))]
pub fn levene<'py>(
    py: Python<'py>,
    gruppi: Vec<Vec<f64>>,
    centro: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let k = gruppi.len();
    if k < 2 {
        return Err(PyValueError::new_err(
            "Levene test requires at least 2 groups.",
        ));
    }
    let centro_norm = centro.to_lowercase();
    if !matches!(centro_norm.as_str(), "median" | "mean" | "trimmed") {
        return Err(PyValueError::new_err(
            "centro must be 'median', 'mean', or 'trimmed'.",
        ));
    }
    let mut n_tot = 0usize;
    for (idx, g) in gruppi.iter().enumerate() {
        if g.is_empty() {
            return Err(PyValueError::new_err(format!(
                "Group {} is empty.",
                idx + 1
            )));
        }
        finite(g, "gruppi")?;
        n_tot += g.len();
    }
    if n_tot <= k {
        return Err(PyValueError::new_err(
            "Total sample size must exceed the number of groups.",
        ));
    }

    let (f_stat, p_val, df1, df2) = py.detach(|| {
        let mut z_gruppi: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut medie_z: Vec<f64> = Vec::with_capacity(k);
        let mut somma_tot = 0.0;

        for g in &gruppi {
            let c = match centro_norm.as_str() {
                "mean" => mean(g),
                "median" => {
                    let mut s = g.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    mediana(&s)
                }
                _ => {
                    let mut s = g.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    media_troncata_10(&s)
                }
            };
            let z: Vec<f64> = g.iter().map(|v| (v - c).abs()).collect();
            let mz = mean(&z);
            somma_tot += mz * z.len() as f64;
            medie_z.push(mz);
            z_gruppi.push(z);
        }

        let media_globale = somma_tot / n_tot as f64;
        let ss_between = compensated_sum(
            z_gruppi
                .iter()
                .zip(&medie_z)
                .map(|(z, &mz)| z.len() as f64 * (mz - media_globale).powi(2)),
        );
        let ss_within = compensated_sum(
            z_gruppi
                .iter()
                .zip(&medie_z)
                .flat_map(|(z, &mz)| z.iter().map(move |&zij| (zij - mz).powi(2))),
        );

        let df1 = (k - 1) as f64;
        let df2 = (n_tot - k) as f64;
        if ss_within <= 0.0 {
            return Err(PyValueError::new_err(
                "Within-group residual variance is zero; Levene test is undefined.",
            ));
        }
        let f = (ss_between / df1) / (ss_within / df2);
        let p = fisher_f_p_value(f, df1, df2);
        Ok((f, p, df1, df2))
    })?;

    let metodo = match centro_norm.as_str() {
        "median" => "Brown-Forsythe test (Levene centered on median)",
        "mean" => "Levene test (centered on mean)",
        _ => "Levene test (centered on 10% trimmed mean)",
    };

    let out = PyDict::new(py);
    out.set_item("statistic", f_stat)?;
    out.set_item("p_value", p_val)?;
    out.set_item("df1", df1)?;
    out.set_item("df2", df2)?;
    out.set_item("n", n_tot)?;
    out.set_item("n_groups", k)?;
    out.set_item("center", centro_norm)?;
    out.set_item("method", metodo)?;
    Ok(out)
}
