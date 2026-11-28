//! Column-wise independent t tests. Missing values are omitted per column;
//! other columns stay aligned with groups and errors remain local to a column.
use crate::{
    batch::correggi_p,
    bootstrap_ci::scegli_thread,
    distributions::{student_t_quantile, student_t_two_tailed_p},
    validation::{compensated_sum, mean},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

#[derive(Clone)]
struct Test {
    n1: usize,
    n2: usize,
    m1: f64,
    m2: f64,
    t: f64,
    df: f64,
    se: f64,
    p: f64,
    lower: f64,
    upper: f64,
    error: Option<String>,
}
fn one(a: &[f64], b: &[f64], pooled: bool, alpha: f64) -> Test {
    let mut result = Test {
        n1: a.len(),
        n2: b.len(),
        m1: f64::NAN,
        m2: f64::NAN,
        t: f64::NAN,
        df: f64::NAN,
        se: f64::NAN,
        p: f64::NAN,
        lower: f64::NAN,
        upper: f64::NAN,
        error: None,
    };
    if a.len() < 2 || b.len() < 2 {
        result.error = Some("At least two valid observations per group are required.".into());
        return result;
    }
    let m1 = mean(a);
    let m2 = mean(b);
    let n1 = a.len() as f64;
    let n2 = b.len() as f64;
    result.m1 = m1;
    result.m2 = m2;
    let v1 = compensated_sum(a.iter().map(|x| (x - m1).powi(2))) / (n1 - 1.0);
    let v2 = compensated_sum(b.iter().map(|x| (x - m2).powi(2))) / (n2 - 1.0);
    let (se2, df) = if pooled {
        let df = n1 + n2 - 2.0;
        (
            ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) / df * (1.0 / n1 + 1.0 / n2),
            df,
        )
    } else {
        let s = v1 / n1 + v2 / n2;
        (
            s,
            s * s / ((v1 / n1).powi(2) / (n1 - 1.0) + (v2 / n2).powi(2) / (n2 - 1.0)),
        )
    };
    if !se2.is_finite() || se2 <= 0.0 || !df.is_finite() || df <= 0.0 || !(m1 - m2).is_finite() {
        result.error =
            Some("Positive finite sampling variance is required; rescale extreme data.".into());
        return result;
    }
    result.se = se2.sqrt();
    result.df = df;
    result.t = (m1 - m2) / result.se;
    result.p = student_t_two_tailed_p(result.t, df);
    let margin = student_t_quantile(1.0 - alpha / 2.0, df) * result.se;
    result.lower = m1 - m2 - margin;
    result.upper = m1 - m2 + margin;
    result
}

#[pyfunction]
#[pyo3(signature=(colonne,gruppi,gruppo1,gruppo2,var_uguali=false,metodo_p="holm",alpha=0.05,n_thread=None))]
pub fn ttest_colonne<'py>(
    py: Python<'py>,
    colonne: &Bound<'py, PyDict>,
    gruppi: Vec<Option<String>>,
    gruppo1: &str,
    gruppo2: &str,
    var_uguali: bool,
    metodo_p: &str,
    alpha: f64,
    n_thread: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if gruppo1 == gruppo2 || !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
        return Err(PyValueError::new_err(
            "Distinct group labels and alpha in (0,1) are required.",
        ));
    }
    // Validate the correction even with an empty input or no valid tests.
    correggi_p(py, Vec::new(), metodo_p)?;
    let mut names = Vec::new();
    let mut data = Vec::new();
    for (key, value) in colonne.iter() {
        let name = key.extract::<String>()?;
        let values = value.extract::<Vec<Option<f64>>>()?;
        if values.len() != gruppi.len() {
            return Err(PyValueError::new_err(format!(
                "Column {name}: length differs from gruppi."
            )));
        }
        if values.iter().flatten().any(|x| x.is_infinite()) {
            return Err(PyValueError::new_err(format!(
                "Column {name}: infinite values are not missing values."
            )));
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (value, group) in values.iter().zip(&gruppi) {
            if let Some(v) = value.filter(|x| !x.is_nan()) {
                if group.as_deref() == Some(gruppo1) {
                    a.push(v);
                } else if group.as_deref() == Some(gruppo2) {
                    b.push(v);
                }
            }
        }
        names.push(name);
        data.push((a, b));
    }
    let work = data.iter().map(|(a, b)| a.len() + b.len()).sum();
    let threads = scegli_thread(n_thread, work)?.min(data.len().max(1));
    let results: Vec<Test> = py.detach(|| {
        if data.is_empty() {
            return Vec::new();
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = data
                .chunks(data.len().div_ceil(threads))
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|(a, b)| one(a, b, var_uguali, alpha))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("column t-test worker panicked"))
                .collect()
        })
    });
    let adjusted = correggi_p(
        py,
        results
            .iter()
            .map(|r| if r.error.is_none() { Some(r.p) } else { None })
            .collect(),
        metodo_p,
    )?;
    let mut out = Vec::new();
    for ((name, r), padj) in names.into_iter().zip(results).zip(adjusted) {
        let row = PyDict::new(py);
        row.set_item("Variabile", name)?;
        row.set_item("n1", r.n1)?;
        row.set_item("n2", r.n2)?;
        row.set_item("Gruppo_1", gruppo1)?;
        row.set_item("Gruppo_2", gruppo2)?;
        row.set_item("error", &r.error)?;
        for (key, value) in [
            ("media_g1", r.m1),
            ("media_g2", r.m2),
            ("diff_medie", r.m1 - r.m2),
            ("t_stat", r.t),
            ("df", r.df),
            ("se_diff", r.se),
            ("p_value", r.p),
            ("ci_lower", r.lower),
            ("ci_upper", r.upper),
        ] {
            row.set_item(key, if value.is_finite() { Some(value) } else { None })?;
        }
        row.set_item("p_corretto", padj)?;
        row.set_item("metodo_p", metodo_p)?;
        row.set_item(
            "method",
            if var_uguali {
                "Student pooled, two-sided"
            } else {
                "Welch, two-sided"
            },
        )?;
        row.set_item("ci_level", 1.0 - alpha)?;
        row.set_item("ci_adjusted", false)?;
        out.push(row);
    }
    Ok(out)
}
