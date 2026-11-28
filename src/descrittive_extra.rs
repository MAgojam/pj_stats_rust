//! Trimmed/Winsorized means and a distribution-free median confidence interval.
use crate::validation::{finite, mean};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

pub(crate) fn median_interval(
    sorted: &[f64],
    alpha: f64,
) -> (Option<f64>, Option<f64>, usize, f64) {
    // P(Bin(n,.5) < r) determines the two equal tails. Sum in log space so
    // n > 1074 does not underflow the initial binomial mass and invalidate CI.
    let n = sorted.len();
    let mut log_mass = -(n as f64) * std::f64::consts::LN_2;
    let mut tail = 0.0;
    let mut selected = (None, None, 0, 1.0);
    for r in 1..=n.div_ceil(2) {
        tail += log_mass.exp();
        if 2.0 * tail > alpha {
            break;
        }
        selected = (
            Some(sorted[r - 1]),
            Some(sorted[n - r]),
            r,
            1.0 - 2.0 * tail,
        );
        log_mass += ((n - r + 1) as f64).ln() - (r as f64).ln();
    }
    selected
}

#[pyfunction]
#[pyo3(signature=(dati, trim=0.2, alpha=0.05))]
pub fn descrittive_extra<'py>(
    py: Python<'py>,
    mut dati: Vec<f64>,
    trim: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&dati, "dati")?;
    if dati.is_empty()
        || !trim.is_finite()
        || !(0.0..0.5).contains(&trim)
        || !alpha.is_finite()
        || !(0.0..1.0).contains(&alpha)
    {
        return Err(PyValueError::new_err(
            "Nonempty finite data, 0 <= trim < .5 and 0 < alpha < 1 are required.",
        ));
    }
    dati.sort_by(f64::total_cmp);
    let n = dati.len();
    let g = (trim * n as f64).floor() as usize;
    let trimmed = mean(&dati[g..n - g]);
    let mut winsor = dati.clone();
    winsor[..g].fill(dati[g]);
    winsor[n - g..].fill(dati[n - g - 1]);
    let mut modes = Vec::new();
    let mut max_count = 0;
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && dati[end] == dati[start] {
            end += 1;
        }
        let count = end - start;
        if count > max_count {
            modes.clear();
            max_count = count;
        }
        if count == max_count {
            modes.push(dati[start]);
        }
        start = end;
    }
    // Every value occurs once: no empirical mode is singled out.
    if max_count == 1 && n > 1 {
        modes.clear();
    }
    let (lower, upper, rank, coverage) = median_interval(&dati, alpha);
    let median = if n % 2 == 1 {
        dati[n / 2]
    } else {
        dati[n / 2 - 1] * 0.5 + dati[n / 2] * 0.5
    };
    let out = PyDict::new(py);
    out.set_item("n", n)?;
    out.set_item("trim", trim)?;
    out.set_item("trim_each_tail", g)?;
    out.set_item("media_troncata", trimmed)?;
    out.set_item("media_winsorizzata", mean(&winsor))?;
    out.set_item("mode", modes)?;
    out.set_item("mode_frequency", max_count)?;
    out.set_item("mediana", median)?;
    out.set_item("ci_lower", lower)?;
    out.set_item("ci_upper", upper)?;
    out.set_item("ci_level", 1.0 - alpha)?;
    out.set_item("ci_coverage", coverage)?;
    out.set_item("ci_rank", rank)?;
    out.set_item("ci_bounded", lower.is_some())?;
    out.set_item(
        "ci_method",
        "equal-tailed binomial order statistics; continuous-population median",
    )?;
    Ok(out)
}
