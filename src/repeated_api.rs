//! Python adapters for repeated-measures models. Heavy calculations run detached.
use crate::repeated::{self, Measures, Raw};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::collections::BTreeMap;
type Columns = Vec<Vec<Option<f64>>>;
type Groups = Option<Vec<Option<String>>>;
type Covariates = BTreeMap<String, Vec<Option<f64>>>;

fn render<'py>(py: Python<'py>, raw: Raw, model: &str) -> PyResult<Bound<'py, PyDict>> {
    let missing = raw.missing.clone();
    let r = py
        .detach(|| repeated::analyze(raw))
        .map_err(PyValueError::new_err)?;
    py.check_signals()?;
    let out = PyDict::new(py);
    out.set_item("model", model)?;
    out.set_item("n_input", r.n_input)?;
    out.set_item("n_subjects", r.included.len())?;
    out.set_item("n_excluded", r.n_input - r.included.len())?;
    out.set_item("included_rows", r.included)?;
    out.set_item("outcomes", r.outcomes)?;
    out.set_item("levels", r.levels)?;
    out.set_item("groups", r.groups)?;
    out.set_item("covariate_reference", r.references)?;
    out.set_item("subject_error_df", r.error_df)?;
    out.set_item("ss_type", "III (partial); equally weighted group levels")?;
    out.set_item("missing", missing)?;
    let mut rows = Vec::new();
    for row in r.univariate {
        let d = PyDict::new(py);
        d.set_item("Outcome", row.outcome)?;
        d.set_item("Effect", row.effect)?;
        d.set_item("Stratum", row.stratum)?;
        d.set_item("SS", row.ss)?;
        d.set_item("Error_SS", row.error_ss)?;
        d.set_item("F", row.f)?;
        d.set_item("df1", row.df1)?;
        d.set_item("df2", row.df2)?;
        d.set_item("p_value", row.p)?;
        d.set_item("partial_eta_sq", row.eta)?;
        d.set_item("epsilon_GG", row.gg)?;
        d.set_item("epsilon_HF", row.hf)?;
        d.set_item("p_GG", row.p_gg)?;
        d.set_item("p_HF", row.p_hf)?;
        d.set_item("status", row.status)?;
        rows.push(d);
    }
    out.set_item("univariate", rows)?;
    let mut rows = Vec::new();
    for row in r.multivariate {
        let d = PyDict::new(py);
        d.set_item("Effect", row.effect)?;
        d.set_item("Stratum", row.stratum)?;
        d.set_item("Statistic", row.statistic)?;
        d.set_item("Value", row.value)?;
        d.set_item("F", row.f)?;
        d.set_item("df1", row.df1)?;
        d.set_item("df2", row.df2)?;
        d.set_item("p_value", row.p)?;
        d.set_item("status", row.status)?;
        rows.push(d);
    }
    out.set_item("multivariate", rows)?;
    let mut rows = Vec::new();
    for row in r.sphericity {
        let d = PyDict::new(py);
        d.set_item("Outcome", row.outcome)?;
        d.set_item(
            "epsilon_GG",
            if row.gg.is_finite() {
                Some(row.gg)
            } else {
                None
            },
        )?;
        d.set_item("epsilon_HF", row.hf)?;
        d.set_item("Mauchly_W", row.w)?;
        d.set_item("chi2", row.chi2)?;
        d.set_item("df", row.df)?;
        d.set_item("p_value", row.p)?;
        d.set_item("status", row.status)?;
        rows.push(d);
    }
    out.set_item("sphericity", rows)?;
    let mut rows = Vec::new();
    for row in r.descriptives {
        let d = PyDict::new(py);
        d.set_item("Outcome", row.outcome)?;
        d.set_item("Group", row.group)?;
        d.set_item("Level", row.level)?;
        d.set_item("N", row.n)?;
        d.set_item("Mean", row.mean)?;
        d.set_item("SD", row.sd)?;
        rows.push(d);
    }
    out.set_item("descriptives", rows)?;
    out.set_item("notes",vec!["One within-subject factor; wide columns in explicit time order, one row per subject.","Covariates are centered at the retained-subject mean. Group levels use sum contrasts.","Time is the equally weighted mean profile across group levels at centered covariates; other terms are partial hypotheses.","Covariate-by-time terms are included; group-by-covariate interactions and time-varying covariates are not supported.","Univariate sphericity diagnostics/corrections apply separately to each outcome; the joint multivariate test does not assume sphericity.","Classical repeated-measures GLM, not a random-effects/mixed model. No imputation; inspect subject exclusions and unavailable statuses.","Raw descriptive cell means are not covariate-adjusted marginal means. Multiplicity across outcomes/effects is not adjusted automatically."])?;
    Ok(out)
}
fn raw(m: Measures, g: Groups, c: Covariates, l: Option<Vec<String>>, missing: &str) -> Raw {
    Raw {
        measures: m,
        groups: g,
        covariates: c,
        levels: l,
        missing: missing.into(),
    }
}
/// One outcome, one ordered within-subject factor; optional between-subject groups.
#[pyfunction]
#[pyo3(signature=(misure, gruppi=None, livelli=None, missing="listwise"))]
pub fn rm_anova<'py>(
    py: Python<'py>,
    misure: Columns,
    gruppi: Groups,
    livelli: Option<Vec<String>>,
    missing: &str,
) -> PyResult<Bound<'py, PyDict>> {
    render(
        py,
        raw(
            BTreeMap::from([("Outcome".into(), misure)]),
            gruppi,
            BTreeMap::new(),
            livelli,
            missing,
        ),
        "RM-ANOVA",
    )
}
/// RM-ANOVA adjusted for named subject-level continuous covariates.
#[pyfunction]
#[pyo3(signature=(misure, covariate, gruppi=None, livelli=None, missing="listwise"))]
pub fn rm_ancova<'py>(
    py: Python<'py>,
    misure: Columns,
    covariate: Covariates,
    gruppi: Groups,
    livelli: Option<Vec<String>>,
    missing: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if covariate.is_empty() {
        return Err(PyValueError::new_err(
            "RM-ANCOVA requires at least one named subject-level covariate.",
        ));
    }
    render(
        py,
        raw(
            BTreeMap::from([("Outcome".into(), misure)]),
            gruppi,
            covariate,
            livelli,
            missing,
        ),
        "RM-ANCOVA",
    )
}
/// Doubly multivariate RM: named outcomes observed at the same ordered levels.
#[pyfunction]
#[pyo3(signature=(misure, gruppi=None, livelli=None, missing="listwise"))]
pub fn rm_manova<'py>(
    py: Python<'py>,
    misure: Measures,
    gruppi: Groups,
    livelli: Option<Vec<String>>,
    missing: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if misure.len() < 2 {
        return Err(PyValueError::new_err(
            "RM-MANOVA requires at least two named outcomes measured at the same levels.",
        ));
    }
    render(
        py,
        raw(misure, gruppi, BTreeMap::new(), livelli, missing),
        "RM-MANOVA",
    )
}
/// Doubly multivariate RM adjusted for named subject-level continuous covariates.
#[pyfunction]
#[pyo3(signature=(misure, covariate, gruppi=None, livelli=None, missing="listwise"))]
pub fn rm_mancova<'py>(
    py: Python<'py>,
    misure: Measures,
    covariate: Covariates,
    gruppi: Groups,
    livelli: Option<Vec<String>>,
    missing: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if misure.len() < 2 || covariate.is_empty() {
        return Err(PyValueError::new_err(
            "RM-MANCOVA requires at least two named outcomes and one subject-level covariate.",
        ));
    }
    render(
        py,
        raw(misure, gruppi, covariate, livelli, missing),
        "RM-MANCOVA",
    )
}
