//! Prospective power: balanced common-SD t tests and fixed-effects one-way ANOVA.
use crate::distributions::student_t_quantile;
use crate::distributions_api::{f_cdf_valore, f_sf_valore, quantile_positivo};
use crate::noncentrale::{ncf_cdf_valore, nct_cdf_valore};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn check_alpha(alpha: f64) -> PyResult<()> {
    if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
        return Err(PyValueError::new_err("alpha must be in (0,1)."));
    }
    Ok(())
}
fn t_value(n: f64, effect: f64, kind: &str, alpha: f64, alt: &str) -> PyResult<f64> {
    check_alpha(alpha)?;
    if !n.is_finite() || n < 2.0 || !effect.is_finite() {
        return Err(PyValueError::new_err(
            "n >= 2 and a finite standardized effect are required.",
        ));
    }
    let (df, ncp) = match kind {
        "indipendenti" => (2.0 * n - 2.0, effect * (n / 2.0).sqrt()),
        "singolo" | "appaiato" => (n - 1.0, effect * n.sqrt()),
        _ => {
            return Err(PyValueError::new_err(
                "tipo: indipendenti, singolo or appaiato.",
            ));
        }
    };
    let p = match alt {
        "two-sided" => {
            let c = student_t_quantile(1.0 - alpha / 2.0, df);
            nct_cdf_valore(-c, df, ncp) + nct_cdf_valore(-c, df, -ncp)
        }
        "greater" => nct_cdf_valore(-student_t_quantile(1.0 - alpha, df), df, -ncp),
        "less" => nct_cdf_valore(-student_t_quantile(1.0 - alpha, df), df, ncp),
        _ => {
            return Err(PyValueError::new_err(
                "alternativa: two-sided, greater or less.",
            ));
        }
    };
    if !p.is_finite() {
        return Err(PyValueError::new_err(
            "Noncentral t calculation did not converge.",
        ));
    }
    Ok(p.clamp(0.0, 1.0))
}

/// n is per group for independent groups; paired effect uses SD of within-pair differences.
#[pyfunction]
#[pyo3(signature=(n,effetto,tipo="indipendenti",alpha=0.05,alternativa="two-sided"))]
pub fn potenza_t(n: f64, effetto: f64, tipo: &str, alpha: f64, alternativa: &str) -> PyResult<f64> {
    t_value(n, effetto, tipo, alpha, alternativa)
}

fn minimum_n<F: Fn(usize) -> PyResult<f64>>(target: f64, eval: F) -> PyResult<(usize, f64, f64)> {
    if !target.is_finite() || !(0.0..1.0).contains(&target) {
        return Err(PyValueError::new_err("potenza must be in (0,1)."));
    }
    let mut high = 2;
    while eval(high)? < target {
        high *= 2;
        if high > 10_000_000 {
            return Err(PyValueError::new_err(
                "Target not attainable within 10000000 observations per group; check effect and alternative.",
            ));
        }
    }
    let mut low = 2;
    while low < high {
        let mid = low + (high - low) / 2;
        if eval(mid)? >= target {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    Ok((low, eval(low)?, if low > 2 { eval(low - 1)? } else { 0.0 }))
}
fn size_result<'py>(
    py: Python<'py>,
    n: usize,
    p: f64,
    previous: f64,
    target: f64,
    method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("n_per_group", n)?;
    out.set_item("potenza", p)?;
    out.set_item(
        "potenza_previous_n",
        if n > 2 { Some(previous) } else { None },
    )?;
    out.set_item("target", target)?;
    out.set_item("method", method)?;
    Ok(out)
}
#[pyfunction]
#[pyo3(signature=(effetto,potenza=0.8,tipo="indipendenti",alpha=0.05,alternativa="two-sided"))]
pub fn numerosita_t<'py>(
    py: Python<'py>,
    effetto: f64,
    potenza: f64,
    tipo: &str,
    alpha: f64,
    alternativa: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (n, p, previous) = py.detach(|| {
        minimum_n(potenza, |n| {
            t_value(n as f64, effetto, tipo, alpha, alternativa)
        })
    })?;
    size_result(
        py,
        n,
        p,
        previous,
        potenza,
        "balanced t; integer minimum; paired n means pairs",
    )
}
fn anova_value(k: usize, n: f64, f: f64, alpha: f64) -> PyResult<f64> {
    check_alpha(alpha)?;
    if !(2..=100).contains(&k) || !n.is_finite() || n < 2.0 || !f.is_finite() || f < 0.0 {
        return Err(PyValueError::new_err(
            "2 <= k <= 100, n >= 2 and finite effetto_f >= 0 are required.",
        ));
    }
    let d1 = (k - 1) as f64;
    let d2 = k as f64 * (n - 1.0);
    let critical = quantile_positivo(
        1.0 - alpha,
        |x| f_cdf_valore(x, d1, d2),
        |x| f_sf_valore(x, d1, d2),
    );
    let p = 1.0 - ncf_cdf_valore(critical, d1, d2, k as f64 * n * f * f);
    if !p.is_finite() {
        return Err(PyValueError::new_err(
            "Noncentral F calculation did not converge.",
        ));
    }
    Ok(p.clamp(0.0, 1.0))
}
#[pyfunction]
#[pyo3(signature=(k,n,effetto_f,alpha=0.05))]
pub fn potenza_anova(k: usize, n: f64, effetto_f: f64, alpha: f64) -> PyResult<f64> {
    anova_value(k, n, effetto_f, alpha)
}
#[pyfunction]
#[pyo3(signature=(k,effetto_f,potenza=0.8,alpha=0.05))]
pub fn numerosita_anova<'py>(
    py: Python<'py>,
    k: usize,
    effetto_f: f64,
    potenza: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (n, p, previous) =
        py.detach(|| minimum_n(potenza, |n| anova_value(k, n as f64, effetto_f, alpha)))?;
    size_result(
        py,
        n,
        p,
        previous,
        potenza,
        "balanced fixed-effects one-way ANOVA; integer minimum",
    )
}
