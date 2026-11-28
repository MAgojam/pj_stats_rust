// Distribuzioni di probabilita' esposte a Python: normale, t di Student, chi-quadro e F di Fisher.
// Per ognuna: cdf (coda sinistra), sf (coda destra, accurata anche per probabilita' minuscole) e quantile.
// Il primo argomento accetta un numero oppure una lista di numeri; i parametri (df) sono scalari.
use crate::distributions::{
    betainc, chi_squared_p_value, fisher_f_p_value, gammp, normal_cdf, normal_quantile,
    student_t_cdf, student_t_quantile,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyFloat, PyList},
};

pub(crate) fn controlla_df(nome: &str, df: f64) -> PyResult<f64> {
    if df.is_finite() && df > 0.0 {
        Ok(df)
    } else {
        Err(PyValueError::new_err(format!(
            "{nome} must be a positive finite number."
        )))
    }
}

/// Applica `f` a un numero o a una lista di numeri; con `probabilita` i valori devono stare in [0, 1].
/// I NaN passano invariati e producono NaN.
pub(crate) fn applica<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    probabilita: bool,
    f: impl Fn(f64) -> f64,
) -> PyResult<Bound<'py, PyAny>> {
    let controlla = |v: f64| -> PyResult<f64> {
        if probabilita && !v.is_nan() && !(0.0..=1.0).contains(&v) {
            Err(PyValueError::new_err(
                "Probabilities must be between 0 and 1.",
            ))
        } else {
            Ok(v)
        }
    };
    if let Ok(v) = x.extract::<f64>() {
        return Ok(PyFloat::new(py, f(controlla(v)?)).into_any());
    }
    let valori: Vec<f64> = x
        .extract()
        .map_err(|_| PyValueError::new_err("Expected a number or a list of numbers."))?;
    let mut risultato = Vec::with_capacity(valori.len());
    for v in valori {
        risultato.push(f(controlla(v)?));
    }
    Ok(PyList::new(py, risultato)?.into_any())
}

/// Quantile di una distribuzione su (0, +inf) per bisezione: usa la CDF per p < 0.5 e la coda
/// destra per p >= 0.5, cosi' il confronto resta accurato in entrambe le code.
pub(crate) fn quantile_positivo(p: f64, cdf: impl Fn(f64) -> f64, sf: impl Fn(f64) -> f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let oltre = |x: f64| {
        if p < 0.5 {
            cdf(x) >= p
        } else {
            sf(x) <= 1.0 - p
        }
    };
    let mut basso = 0.0;
    let mut alto = 1.0;
    while !oltre(alto) {
        basso = alto;
        alto *= 2.0;
        if !alto.is_finite() {
            return f64::INFINITY;
        }
    }
    for _ in 0..2000 {
        let medio = basso + (alto - basso) * 0.5;
        if medio == basso || medio == alto {
            break;
        }
        if oltre(medio) {
            alto = medio;
        } else {
            basso = medio;
        }
    }
    basso + (alto - basso) * 0.5
}

fn chi2_cdf_valore(x: f64, df: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x <= 0.0 {
        0.0
    } else if x == f64::INFINITY {
        1.0
    } else {
        gammp(0.5 * df, 0.5 * x)
    }
}

fn chi2_sf_valore(x: f64, df: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x <= 0.0 {
        1.0
    } else {
        chi_squared_p_value(x, df)
    }
}

pub(crate) fn f_cdf_valore(x: f64, df1: f64, df2: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let u = df1 * x;
    if !u.is_finite() {
        return 1.0;
    }
    betainc(0.5 * df1, 0.5 * df2, u / (u + df2))
}

pub(crate) fn f_sf_valore(x: f64, df1: f64, df2: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x <= 0.0 {
        1.0
    } else {
        fisher_f_p_value(x, df1, df2)
    }
}

/// CDF della normale standard.
#[pyfunction]
pub fn normale_cdf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    applica(py, x, false, normal_cdf)
}

/// Coda destra della normale standard.
#[pyfunction]
pub fn normale_sf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    applica(py, x, false, |v| normal_cdf(-v))
}

/// Quantile della normale standard.
#[pyfunction]
pub fn normale_quantile<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    applica(py, p, true, normal_quantile)
}

/// CDF della t di Student.
#[pyfunction]
pub fn t_cdf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, df: f64) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    applica(py, x, false, move |v| student_t_cdf(v, df))
}

/// Coda destra della t di Student.
#[pyfunction]
pub fn t_sf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, df: f64) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    applica(py, x, false, move |v| student_t_cdf(-v, df))
}

/// Quantile della t di Student.
#[pyfunction]
pub fn t_quantile<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    df: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    applica(py, p, true, move |v| student_t_quantile(v, df))
}

/// CDF del chi-quadro.
#[pyfunction]
pub fn chi2_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    applica(py, x, false, move |v| chi2_cdf_valore(v, df))
}

/// Coda destra del chi-quadro (p-value del test).
#[pyfunction]
pub fn chi2_sf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    applica(py, x, false, move |v| chi2_sf_valore(v, df))
}

/// Quantile del chi-quadro.
#[pyfunction]
pub fn chi2_quantile<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    df: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    applica(py, p, true, move |v| {
        quantile_positivo(v, |x| chi2_cdf_valore(x, df), |x| chi2_sf_valore(x, df))
    })
}

/// CDF della F di Fisher.
#[pyfunction]
pub fn f_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df1: f64,
    df2: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (df1, df2) = (controlla_df("df1", df1)?, controlla_df("df2", df2)?);
    applica(py, x, false, move |v| f_cdf_valore(v, df1, df2))
}

/// Coda destra della F di Fisher (p-value del test).
#[pyfunction]
pub fn f_sf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df1: f64,
    df2: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (df1, df2) = (controlla_df("df1", df1)?, controlla_df("df2", df2)?);
    applica(py, x, false, move |v| f_sf_valore(v, df1, df2))
}

/// Quantile della F di Fisher.
#[pyfunction]
pub fn f_quantile<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    df1: f64,
    df2: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (df1, df2) = (controlla_df("df1", df1)?, controlla_df("df2", df2)?);
    applica(py, p, true, move |v| {
        quantile_positivo(
            v,
            |x| f_cdf_valore(x, df1, df2),
            |x| f_sf_valore(x, df1, df2),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_df2_forma_chiusa() {
        // Per df = 2: cdf(x) = 1 - exp(-x/2) e quantile(p) = -2 ln(1 - p)
        for p in [1e-6, 0.01, 0.3, 0.5, 0.9, 0.99, 1.0 - 1e-9] {
            let q = quantile_positivo(p, |x| chi2_cdf_valore(x, 2.0), |x| chi2_sf_valore(x, 2.0));
            let atteso = -2.0 * (-p).ln_1p();
            assert!(((q - atteso) / atteso).abs() < 1e-12, "p = {p}");
        }
    }

    #[test]
    fn f_df2_coda_destra_chiusa() {
        // Per df1 = 2: sf(x) = (1 + 2x/df2)^(-df2/2)
        for (x, df2) in [(0.5_f64, 3.0_f64), (3.0, 10.0), (12.0, 7.0)] {
            let atteso = (1.0 + 2.0 * x / df2).powf(-0.5 * df2);
            assert!(((f_sf_valore(x, 2.0, df2) - atteso) / atteso).abs() < 1e-12);
        }
    }

    #[test]
    fn code_complementari() {
        for (x, df1, df2) in [(0.3, 3.0, 8.0), (2.0, 5.0, 20.0), (9.0, 1.0, 4.0)] {
            assert!((f_cdf_valore(x, df1, df2) + f_sf_valore(x, df1, df2) - 1.0).abs() < 1e-13);
        }
    }
}
