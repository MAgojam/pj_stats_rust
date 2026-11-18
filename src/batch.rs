//! Batch operations with owned inputs: no NumPy, SciPy, pandas or BLAS required.
use crate::validation::{compensated_sum, mean};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Multiple-testing adjustments. Missing entries retain their positions; default multiplicity is the number of valid p-values.
#[pyfunction]
#[pyo3(signature=(p_values, metodo="holm"))]
pub fn correggi_p(
    py: Python<'_>,
    p_values: Vec<Option<f64>>,
    metodo: &str,
) -> PyResult<Vec<Option<f64>>> {
    let method = metodo.to_lowercase();
    if !["holm", "bonferroni", "bh", "fdr", "by", "none"].contains(&method.as_str()) {
        return Err(PyValueError::new_err(
            "metodo: holm, bonferroni, BH/fdr, BY or none.",
        ));
    }
    if p_values
        .iter()
        .flatten()
        .any(|p| !p.is_nan() && (!p.is_finite() || !(0.0..=1.0).contains(p)))
    {
        return Err(PyValueError::new_err(
            "p-values must be in [0,1], None or NaN.",
        ));
    }
    Ok(py.detach(|| {
        let mut sorted: Vec<(usize, f64)> = p_values
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.filter(|x| !x.is_nan()).map(|x| (i, x)))
            .collect();
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut result = vec![None; p_values.len()];
        let m = sorted.len() as f64;
        let harmonic = if method == "by" {
            (1..=sorted.len()).map(|i| 1.0 / (i as f64)).sum()
        } else {
            1.0
        };
        let mut running: f64 = 0.0;
        if method == "bh" || method == "fdr" || method == "by" {
            running = 1.0;
            for (rank, (index, p)) in sorted.iter().enumerate().rev() {
                running = running.min(p * m * harmonic / (rank + 1) as f64);
                result[*index] = Some(running.min(1.0));
            }
        } else {
            for (rank, (index, p)) in sorted.iter().enumerate() {
                let value = match method.as_str() {
                    "holm" => {
                        running = running.max((m - rank as f64) * p);
                        running
                    }
                    "bonferroni" => m * p,
                    _ => *p,
                };
                result[*index] = Some(value.min(1.0));
            }
        }
        result
    }))
}

/// Pearson chi-square for a rectangular frequency table (no Yates correction).
#[pyfunction]
pub fn contingenza<'py>(py: Python<'py>, conteggi: Vec<Vec<f64>>) -> PyResult<Bound<'py, PyDict>> {
    let r = conteggi.len();
    let c = conteggi.first().map_or(0, Vec::len);
    if r < 2 || c < 2 || conteggi.iter().any(|row| row.len() != c) {
        return Err(PyValueError::new_err(
            "conteggi must be a rectangular table with at least 2 rows and 2 columns.",
        ));
    }
    if conteggi
        .iter()
        .flatten()
        .any(|x| !x.is_finite() || *x < 0.0 || x.fract() != 0.0 || *x > 9007199254740991.0)
    {
        return Err(PyValueError::new_err(
            "Counts must be finite nonnegative exact integers.",
        ));
    }
    let row_totals: Vec<f64> = conteggi.iter().map(|v| v.iter().sum()).collect();
    let col_totals: Vec<f64> = (0..c)
        .map(|j| conteggi.iter().map(|row| row[j]).sum())
        .collect();
    let n: f64 = row_totals.iter().sum();
    if n > 9007199254740991.0 || row_totals.iter().chain(&col_totals).any(|v| *v <= 0.0) {
        return Err(PyValueError::new_err(
            "Every margin must be positive and total counts must fit exactly in f64.",
        ));
    }
    let (expected, residuals, chi2, min_expected, small) = py.detach(|| {
        let mut expected = vec![vec![0.0; c]; r];
        let mut residuals = expected.clone();
        let mut chi2 = 0.0;
        let mut min_expected = f64::INFINITY;
        let mut small = 0;
        for i in 0..r {
            for j in 0..c {
                let e = row_totals[i] / n * col_totals[j];
                let residual = (conteggi[i][j] - e) / e.sqrt();
                expected[i][j] = e;
                residuals[i][j] = residual;
                chi2 += residual * residual;
                min_expected = min_expected.min(e);
                if e < 5.0 {
                    small += 1;
                }
            }
        }
        (expected, residuals, chi2, min_expected, small)
    });
    let df = (r - 1) * (c - 1);
    let out = PyDict::new(py);
    out.set_item("chi2", chi2)?;
    out.set_item("df", df)?;
    out.set_item(
        "p_value",
        crate::distributions::chi_squared_p_value(chi2, df as f64),
    )?;
    out.set_item("n", n)?;
    out.set_item(
        "cramers_v",
        (chi2 / (n * ((r - 1).min(c - 1) as f64))).sqrt(),
    )?;
    out.set_item("expected", expected)?;
    out.set_item("pearson_residuals", residuals)?;
    out.set_item("min_expected", min_expected)?;
    out.set_item("cells_expected_lt5", small)?;
    out.set_item(
        "method",
        "Pearson chi-square, asymptotic, no continuity correction",
    )?;
    Ok(out)
}

/// Row summaries preserve input rows; None and NaN are missing, infinities are errors.
#[pyfunction]
#[pyo3(signature=(colonne, statistica="media", min_validi=1))]
pub fn statistiche_righe(
    py: Python<'_>,
    colonne: Vec<Vec<Option<f64>>>,
    statistica: &str,
    min_validi: usize,
) -> PyResult<Vec<Option<f64>>> {
    if colonne.is_empty() || min_validi == 0 || min_validi > colonne.len() {
        return Err(PyValueError::new_err(
            "Provide columns and min_validi between 1 and their count.",
        ));
    }
    let n = colonne[0].len();
    if colonne.iter().any(|v| v.len() != n) {
        return Err(PyValueError::new_err(
            "All columns must have equal row counts.",
        ));
    }
    if colonne.iter().flatten().flatten().any(|x| x.is_infinite()) {
        return Err(PyValueError::new_err("Infinite values are not supported."));
    }
    if !["media", "somma", "min", "max", "dev_std", "n_validi"].contains(&statistica) {
        return Err(PyValueError::new_err(
            "statistica: media, somma, min, max, dev_std or n_validi.",
        ));
    }
    let result = py.detach(|| {
        let mut out = Vec::with_capacity(n);
        let mut row = Vec::with_capacity(colonne.len());
        for i in 0..n {
            row.clear();
            for column in &colonne {
                if let Some(v) = column[i] {
                    if !v.is_nan() {
                        row.push(v);
                    }
                }
            }
            if statistica == "n_validi" {
                out.push(Some(row.len() as f64));
                continue;
            }
            if row.len() < min_validi || (statistica == "dev_std" && row.len() < 2) {
                out.push(None);
                continue;
            }
            let v = match statistica {
                "media" => mean(&row),
                "somma" => compensated_sum(row.iter().copied()),
                "min" => row.iter().copied().fold(f64::INFINITY, f64::min),
                "max" => row.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                _ => {
                    let m = mean(&row);
                    (row.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (row.len() - 1) as f64)
                        .sqrt()
                }
            };
            out.push(Some(v));
        }
        out
    });
    if result.iter().flatten().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("Row statistic exceeds finite range."));
    }
    Ok(result)
}

#[pyfunction]
#[pyo3(signature=(dati, statistica="media", n_reps=10000, alpha=0.05, seed=123456789))]
pub fn bootstrap_statistica<'py>(
    py: Python<'py>,
    dati: Vec<f64>,
    statistica: &str,
    n_reps: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    crate::bootstrap::bootstrap_impl(py, &dati, n_reps, alpha, seed, statistica)
}
