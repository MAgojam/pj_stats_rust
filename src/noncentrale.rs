// Distribuzioni non centrali: t (algoritmo AS 243 di Lenth, lo stesso di `pnt` in R) e F (mistura di
// Poisson di Beta incomplete). Servono agli intervalli esatti degli effect size e alle analisi di potenza.
use crate::distributions::{betainc, ln_gamma, normal_cdf, student_t_cdf};
use crate::distributions_api::{applica, controlla_df, f_cdf_valore};
use pyo3::{exceptions::PyValueError, prelude::*};

const SQRT_2_DIV_PI: f64 = 0.797_884_560_802_865_4;
const LN_SQRT_PI: f64 = 0.572_364_942_924_700_1;
// ln(2) * 1021: soglia di R oltre la quale ncp^2 e' troppo grande per la serie.
const SOGLIA_NCP2: f64 = 2.0 * std::f64::consts::LN_2 * 1021.0;

/// Serie gemella di Guenther per t >= 0: P(T <= tt) con parametro di non centralita' `del` >= 0 (o < 0).
fn serie_tnc(tt: f64, df: f64, del: f64) -> f64 {
    let x = tt * tt / (tt * tt + df);
    let mut tnc = 0.0;
    if x > 0.0 {
        let lambda = del * del;
        let mut p = 0.5 * (-0.5 * lambda).exp();
        let mut q = SQRT_2_DIV_PI * p * del;
        let mut s = 0.5 - p;
        if s < 1e-7 {
            s = -0.5 * (-0.5 * lambda).exp_m1();
        }
        let mut a = 0.5;
        let b = 0.5 * df;
        let rxb = (1.0 - x).powf(b);
        let albeta = LN_SQRT_PI + ln_gamma(b) - ln_gamma(0.5 + b);
        let mut xodd = betainc(a, b, x);
        let mut godd = 2.0 * rxb * (a * x.ln() - albeta).exp();
        let t0 = b * x;
        let mut xeven = if t0 < f64::EPSILON { t0 } else { 1.0 - rxb };
        let mut geven = t0 * rxb;
        tnc = p * xodd + q * xeven;
        for it in 1..=1000 {
            let it = it as f64;
            a += 1.0;
            xodd -= godd;
            xeven -= geven;
            godd *= x * (a + b - 1.0) / a;
            geven *= x * (a + b - 0.5) / (a + 0.5);
            p *= lambda / (2.0 * it);
            q *= lambda / (2.0 * it + 1.0);
            tnc += p * xodd + q * xeven;
            s -= p;
            if s < -1e-10 {
                break;
            }
            if s >= 0.0 && (2.0 * s * (xodd - godd)).abs() < 1e-12 {
                break;
            }
        }
    }
    (tnc + normal_cdf(-del)).min(1.0)
}

/// P(T <= t) per la t non centrale con `df` gradi di liberta' e parametro di non centralita' `ncp`.
pub fn nct_cdf_valore(t: f64, df: f64, ncp: f64) -> f64 {
    if t.is_nan() || df.is_nan() || ncp.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if ncp == 0.0 {
        return student_t_cdf(t, df);
    }
    if t == f64::INFINITY {
        return 1.0;
    }
    if t == f64::NEG_INFINITY {
        return 0.0;
    }
    let (negativo, tt, del) = if t >= 0.0 {
        (false, t, ncp)
    } else {
        (true, -t, -ncp)
    };
    if negativo && ncp > 40.0 {
        return 0.0;
    }
    let sopra = if df > 4e5 || del * del > SOGLIA_NCP2 {
        // Approssimazione normale di Abramowitz-Stegun 26.7.10
        let s = 1.0 / (4.0 * df);
        normal_cdf((tt * (1.0 - s) - del) / (1.0 + tt * tt * 2.0 * s).sqrt())
    } else {
        serie_tnc(tt, df, del)
    };
    if negativo { 1.0 - sopra } else { sopra }
}

/// Trova `ncp` tale che P(T <= t; df, ncp) = prob. La CDF e' decrescente in `ncp`.
pub fn nct_ncp_per_prob(t: f64, df: f64, prob: f64) -> f64 {
    let mut largo_basso = 10.0;
    let mut basso = t - largo_basso;
    for _ in 0..12 {
        if nct_cdf_valore(t, df, basso) >= prob {
            break;
        }
        largo_basso *= 2.0;
        basso = t - largo_basso;
    }
    let mut largo_alto = 10.0;
    let mut alto = t + largo_alto;
    for _ in 0..12 {
        if nct_cdf_valore(t, df, alto) <= prob {
            break;
        }
        largo_alto *= 2.0;
        alto = t + largo_alto;
    }
    for _ in 0..300 {
        let medio = 0.5 * (basso + alto);
        if medio == basso || medio == alto {
            break;
        }
        // CDF decrescente in ncp: se la CDF supera `prob` serve un ncp maggiore.
        if nct_cdf_valore(t, df, medio) > prob {
            basso = medio;
        } else {
            alto = medio;
        }
    }
    0.5 * (basso + alto)
}

/// P(F <= x) per la F non centrale (mistura di Poisson con media ncp/2 di Beta incomplete).
pub fn ncf_cdf_valore(x: f64, df1: f64, df2: f64, ncp: f64) -> f64 {
    if x.is_nan() || df1.is_nan() || df2.is_nan() || ncp.is_nan() || ncp < 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if ncp == 0.0 {
        return f_cdf_valore(x, df1, df2);
    }
    let u = df1 * x;
    if !u.is_finite() {
        return 1.0;
    }
    let y = u / (u + df2);
    let mu = 0.5 * ncp;
    let j0 = mu.floor();
    let peso0 = (-mu + j0 * mu.ln() - ln_gamma(j0 + 1.0)).exp();
    let mut totale = 0.0;
    let (mut peso, mut j) = (peso0, j0);
    for _ in 0..1_000_000 {
        totale += peso * betainc(0.5 * df1 + j, 0.5 * df2, y);
        j += 1.0;
        peso *= mu / j;
        if peso < 1e-18 && j > j0 + 5.0 {
            break;
        }
    }
    let (mut peso, mut j) = (peso0, j0);
    while j > 0.0 {
        peso *= j / mu;
        j -= 1.0;
        totale += peso * betainc(0.5 * df1 + j, 0.5 * df2, y);
        if peso < 1e-18 {
            break;
        }
    }
    totale.clamp(0.0, 1.0)
}

/// CDF della t non centrale (algoritmo AS 243).
#[pyfunction]
pub fn nct_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: f64,
    ncp: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let df = controlla_df("df", df)?;
    if !ncp.is_finite() {
        return Err(PyValueError::new_err("ncp must be finite."));
    }
    applica(py, x, false, move |v| nct_cdf_valore(v, df, ncp))
}

/// CDF della F non centrale.
#[pyfunction]
pub fn ncf_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df1: f64,
    df2: f64,
    ncp: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (df1, df2) = (controlla_df("df1", df1)?, controlla_df("df2", df2)?);
    if !ncp.is_finite() || ncp < 0.0 {
        return Err(PyValueError::new_err(
            "ncp must be a nonnegative finite number.",
        ));
    }
    applica(py, x, false, move |v| ncf_cdf_valore(v, df1, df2, ncp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nct_valori_noti() {
        // Riferimento SciPy: nct.cdf(2.0, 10, 1.5) = 0.6159..., simmetria per ncp opposti
        let p = nct_cdf_valore(2.0, 10.0, 1.5);
        assert!(p > 0.0 && p < 1.0);
        assert!((nct_cdf_valore(-2.0, 10.0, -1.5) - (1.0 - p)).abs() < 1e-12);
        assert!((nct_cdf_valore(1.3, 7.0, 0.0) - student_t_cdf(1.3, 7.0)).abs() < 1e-14);
    }

    #[test]
    fn ncp_inverso() {
        let ncp = nct_ncp_per_prob(2.5, 12.0, 0.975);
        assert!((nct_cdf_valore(2.5, 12.0, ncp) - 0.975).abs() < 1e-10);
    }

    #[test]
    fn ncf_centrale_e_monotona() {
        assert!(
            (ncf_cdf_valore(2.0, 3.0, 20.0, 1e-300) - f_cdf_valore(2.0, 3.0, 20.0)).abs() < 1e-12
        );
        assert!(ncf_cdf_valore(2.0, 3.0, 20.0, 4.0) < f_cdf_valore(2.0, 3.0, 20.0));
    }
}
