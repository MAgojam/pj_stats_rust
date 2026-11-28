//! Studentized range by quadrature of its defining normal/chi-square mixture.
//! Tukey-Kramer uses a pooled within-group MSE; Games-Howell uses pair-specific
//! Welch degrees of freedom. No omnibus-test gating, no additional p adjustment.
use crate::{
    distributions::{ln_gamma, normal_cdf},
    validation::{compensated_sum, finite, mean},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::sync::OnceLock;
const X: [f64; 8] = [
    0.09501250983763744,
    0.2816035507792589,
    0.45801677765722737,
    0.6178762444026438,
    0.755404408355003,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
];
const W: [f64; 8] = [
    0.1894506104550685,
    0.1826034150449236,
    0.16915651939500254,
    0.14959598881657673,
    0.12462897125553387,
    0.09515851168249279,
    0.06225352393864789,
    0.027152459411754095,
];
fn integrate<F: Fn(f64) -> f64>(f: F, lo: f64, hi: f64) -> f64 {
    let mid = (lo + hi) * 0.5;
    let half = (hi - lo) * 0.5;
    X.iter()
        .zip(W)
        .map(|(x, w)| w * (f(mid - half * x) + f(mid + half * x)))
        .sum::<f64>()
        * half
}
fn normal_nodes() -> &'static [(f64, f64)] {
    static NODES: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    NODES.get_or_init(|| {
        let mut nodes = Vec::new();
        for i in 0..16 {
            let center = -10.0 + (i as f64 + 0.5) * 1.25;
            for (x, w) in X.iter().zip(W) {
                for sign in [-1.0, 1.0] {
                    let z = center + sign * 0.625 * x;
                    nodes.push((
                        z,
                        0.625 * w * (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt(),
                    ));
                }
            }
        }
        nodes
    })
}
fn normal_range(q: f64, k: usize) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 40.0 {
        return 1.0;
    }
    if k == 2 {
        return (1.0 - 2.0 * normal_cdf(-q / std::f64::consts::SQRT_2)).clamp(0.0, 1.0);
    }
    let sum: f64 = normal_nodes()
        .iter()
        .map(|(z, w)| {
            // Subtract lower tails in the positive tail to avoid cancellation.
            let delta = if *z >= 0.0 {
                normal_cdf(-z) - normal_cdf(-z - q)
            } else {
                normal_cdf(z + q) - normal_cdf(*z)
            };
            w * delta.clamp(0.0, 1.0).powi((k - 1) as i32)
        })
        .sum();
    (k as f64 * sum).clamp(0.0, 1.0)
}
pub(crate) fn range_cdf(q: f64, k: usize, df: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q == f64::INFINITY {
        return 1.0;
    }
    if df == f64::INFINITY {
        return normal_range(q, k);
    }
    if k == 2 {
        return 1.0
            - crate::distributions::student_t_two_tailed_p(q / std::f64::consts::SQRT_2, df);
    }
    // t = sqrt(2 df) log(s), df*s^2 ~ chi-square(df). The transformed
    // density has its mode at zero even for very large df; no narrow peak lost.
    let a = df / 2.0;
    let constant = if a >= 10.0 {
        let inv = 1.0 / a;
        -0.5 * (2.0 * std::f64::consts::PI).ln() - inv / 12.0 + inv.powi(3) / 360.0
            - inv.powi(5) / 1260.0
            + inv.powi(7) / 1680.0
            - inv.powi(9) / 1188.0
    } else {
        2.0_f64.ln() - 0.5 * (2.0 * df).ln() + a * a.ln() - ln_gamma(a) - a
    };
    let scale = (2.0 * df).sqrt();
    let kernel = |t: f64| {
        let y = 2.0 * t / scale;
        let density = (constant - a * (y.exp_m1() - y)).exp();
        if density < 1e-16 {
            0.0
        } else {
            density * normal_range(q * (t / scale).exp(), k)
        }
    };
    (-40..12)
        .map(|i| integrate(kernel, i as f64, i as f64 + 1.0))
        .sum::<f64>()
        .clamp(0.0, 1.0)
}
fn check(k: usize, df: f64) -> PyResult<()> {
    if !(2..=100).contains(&k) || df.is_nan() || df < 1.0 || df == f64::NEG_INFINITY {
        return Err(PyValueError::new_err(
            "Studentized range requires 2 <= k <= 100 and df >= 1 (or +infinity).",
        ));
    }
    Ok(())
}
pub(crate) fn range_quantile(p: f64, k: usize, df: f64) -> f64 {
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let mut high = 4.0;
    while range_cdf(high, k, df) < p && high < 1e12 {
        high *= 2.0;
    }
    let mut low = 0.0;
    for _ in 0..48 {
        let mid = 0.5 * (low + high);
        if range_cdf(mid, k, df) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low + high) * 0.5
}
#[pyfunction]
pub fn range_studentizzato_cdf(py: Python<'_>, q: f64, k: usize, df: f64) -> PyResult<f64> {
    check(k, df)?;
    if q.is_nan() {
        return Err(PyValueError::new_err("q must not be NaN."));
    }
    Ok(py.detach(|| range_cdf(q, k, df)))
}
#[pyfunction]
pub fn range_studentizzato_quantile(py: Python<'_>, p: f64, k: usize, df: f64) -> PyResult<f64> {
    check(k, df)?;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(PyValueError::new_err("p must be in [0,1]."));
    }
    Ok(py.detach(|| range_quantile(p, k, df)))
}
#[derive(Clone)]
struct Pair {
    i: usize,
    j: usize,
    diff: f64,
    se: f64,
    df: f64,
    q: f64,
    p: f64,
    margin: f64,
}
fn pairwise<'py>(
    py: Python<'py>,
    groups: Vec<Vec<f64>>,
    labels: Option<Vec<String>>,
    alpha: f64,
    gh: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let k = groups.len();
    if !(2..=100).contains(&k) || !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
        return Err(PyValueError::new_err(
            "2..100 groups and alpha in (0,1) are required.",
        ));
    }
    let names = labels.unwrap_or_else(|| (1..=k).map(|i| format!("Group {i}")).collect());
    if names.len() != k
        || names.iter().any(|s| s.trim().is_empty())
        || names.iter().collect::<std::collections::HashSet<_>>().len() != k
    {
        return Err(PyValueError::new_err(
            "labels must contain one distinct nonempty name per group.",
        ));
    }
    let mut stats = Vec::new();
    let mut sse = 0.0;
    let mut total = 0;
    for g in &groups {
        finite(g, "group")?;
        if g.len() < 2 {
            return Err(PyValueError::new_err(
                "Each group needs at least two observations.",
            ));
        }
        let m = mean(g);
        let ss = compensated_sum(g.iter().map(|x| (x - m).powi(2)));
        let v = ss / (g.len() - 1) as f64;
        if !v.is_finite() || (gh && v <= 0.0) {
            return Err(PyValueError::new_err(
                "Games-Howell requires positive finite variance in every group; rescale extreme data.",
            ));
        }
        stats.push((g.len() as f64, m, v));
        sse += ss;
        total += g.len();
    }
    let df = (total - k) as f64;
    let mse = sse / df;
    if !mse.is_finite() || mse <= 0.0 {
        return Err(PyValueError::new_err(
            "Positive finite pooled variance is required.",
        ));
    }
    // Refuse an undefined GH pair before starting expensive quadrature.
    let results = py.detach(|| {
        let mut pairs = Vec::new();
        let common_q = if gh {
            0.0
        } else {
            range_quantile(1.0 - alpha, k, df)
        };
        for i in 0..k {
            for j in i + 1..k {
                let (ni, mi, vi) = stats[i];
                let (nj, mj, vj) = stats[j];
                let (se, dfpair) = if gh {
                    let ai = vi / ni;
                    let aj = vj / nj;
                    let r = ai / (ai + aj);
                    (
                        (ai + aj).sqrt(),
                        1.0 / (r * r / (ni - 1.0) + (1.0 - r).powi(2) / (nj - 1.0)),
                    )
                } else {
                    ((mse * (1.0 / ni + 1.0 / nj)).sqrt(), df)
                };
                let diff = mi - mj;
                let q = diff.abs() * std::f64::consts::SQRT_2 / se;
                let critical = if gh {
                    range_quantile(1.0 - alpha, k, dfpair)
                } else {
                    common_q
                };
                pairs.push(Pair {
                    i,
                    j,
                    diff,
                    se,
                    df: dfpair,
                    q,
                    p: 1.0 - range_cdf(q, k, dfpair),
                    margin: critical * se / std::f64::consts::SQRT_2,
                });
            }
        }
        pairs
    });
    let mut out = Vec::new();
    for p in results {
        if !p.diff.is_finite() || !p.margin.is_finite() || !p.p.is_finite() {
            return Err(PyValueError::new_err(
                "Post-hoc calculation failed; rescale data.",
            ));
        }
        let row = PyDict::new(py);
        row.set_item("Gruppo_1", &names[p.i])?;
        row.set_item("Gruppo_2", &names[p.j])?;
        row.set_item("diff_medie", p.diff)?;
        row.set_item("se_diff", p.se)?;
        row.set_item("df", p.df)?;
        row.set_item("q_stat", p.q)?;
        row.set_item("p_value", p.p.clamp(0.0, 1.0))?;
        row.set_item("ci_lower", p.diff - p.margin)?;
        row.set_item("ci_upper", p.diff + p.margin)?;
        row.set_item("ci_level", 1.0 - alpha)?;
        row.set_item(
            "method",
            if gh {
                "Games-Howell (Welch pairwise df)"
            } else {
                "Tukey-Kramer HSD (pooled MSE)"
            },
        )?;
        row.set_item("adjustment", "studentized range, whole family")?;
        out.push(row);
    }
    Ok(out)
}
#[pyfunction]
#[pyo3(signature=(gruppi,labels=None,alpha=0.05))]
pub fn tukey_hsd<'py>(
    py: Python<'py>,
    gruppi: Vec<Vec<f64>>,
    labels: Option<Vec<String>>,
    alpha: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    pairwise(py, gruppi, labels, alpha, false)
}
#[pyfunction]
#[pyo3(signature=(gruppi,labels=None,alpha=0.05))]
pub fn games_howell<'py>(
    py: Python<'py>,
    gruppi: Vec<Vec<f64>>,
    labels: Option<Vec<String>>,
    alpha: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    pairwise(py, gruppi, labels, alpha, true)
}
