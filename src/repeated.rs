//! Repeated-measures GLM: complete subject rows, orthonormal within contrasts,
//! partial (Type III) between-subject hypotheses. No independent-row shortcut.
use crate::{
    distributions::{chi_squared_p_value, fisher_f_p_value},
    linear,
    matrix::Matrix,
};
use std::collections::{BTreeMap, BTreeSet};

pub type Measures = BTreeMap<String, Vec<Vec<Option<f64>>>>;
#[derive(Clone)]
pub struct Raw {
    pub measures: Measures,
    pub groups: Option<Vec<Option<String>>>,
    pub covariates: BTreeMap<String, Vec<Option<f64>>>,
    pub levels: Option<Vec<String>>,
    pub missing: String,
}
#[derive(Clone, Debug)]
pub struct Univariate {
    pub outcome: String,
    pub effect: String,
    pub stratum: String,
    pub ss: f64,
    pub error_ss: f64,
    pub f: Option<f64>,
    pub df1: f64,
    pub df2: f64,
    pub p: Option<f64>,
    pub eta: Option<f64>,
    pub gg: Option<f64>,
    pub hf: Option<f64>,
    pub p_gg: Option<f64>,
    pub p_hf: Option<f64>,
    pub status: String,
}
#[derive(Clone, Debug)]
pub struct Multivariate {
    pub effect: String,
    pub stratum: String,
    pub statistic: String,
    pub value: Option<f64>,
    pub f: Option<f64>,
    pub df1: Option<f64>,
    pub df2: Option<f64>,
    pub p: Option<f64>,
    pub status: String,
}
#[derive(Clone, Debug)]
pub struct Sphericity {
    pub outcome: String,
    pub gg: f64,
    pub hf: Option<f64>,
    pub w: Option<f64>,
    pub chi2: Option<f64>,
    pub df: Option<f64>,
    pub p: Option<f64>,
    pub status: String,
}
#[derive(Clone, Debug)]
pub struct Descriptive {
    pub outcome: String,
    pub group: String,
    pub level: String,
    pub n: usize,
    pub mean: f64,
    pub sd: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct Report {
    pub n_input: usize,
    pub included: Vec<usize>,
    pub outcomes: Vec<String>,
    pub levels: Vec<String>,
    pub groups: Vec<String>,
    pub references: BTreeMap<String, f64>,
    pub error_df: usize,
    pub univariate: Vec<Univariate>,
    pub multivariate: Vec<Multivariate>,
    pub sphericity: Vec<Sphericity>,
    pub descriptives: Vec<Descriptive>,
}
fn finite_opt(value: Option<f64>) -> bool {
    value.is_some_and(f64::is_finite)
}
fn block(m: &Matrix, indices: &[usize]) -> Matrix {
    let mut result = Matrix::zeros(indices.len(), indices.len());
    for (r, &i) in indices.iter().enumerate() {
        for (c, &j) in indices.iter().enumerate() {
            result.set(r, c, m.get(i, j));
        }
    }
    result
}
fn trace(m: &Matrix) -> f64 {
    (0..m.rows).map(|i| m.get(i, i)).sum()
}
fn logdet_spd(m: &Matrix) -> Option<f64> {
    let mut l = Matrix::zeros(m.rows, m.cols);
    let mut logdet = 0.;
    for i in 0..m.rows {
        for j in 0..=i {
            let mut value = m.get(i, j);
            for k in 0..j {
                value -= l.get(i, k) * l.get(j, k);
            }
            if i == j {
                if !value.is_finite() || value <= 1e-12 {
                    return None;
                }
                l.set(i, j, value.sqrt());
                logdet += value.ln();
            } else {
                l.set(i, j, value / l.get(j, j));
            }
        }
    }
    Some(logdet)
}
fn sphericity(e: &Matrix, outcome: &str, df_error: usize, n_times: usize) -> Sphericity {
    let d = e.rows;
    let df = df_error as f64;
    let mut result = Sphericity {
        outcome: outcome.into(),
        gg: 1.,
        hf: Some(1.),
        w: None,
        chi2: None,
        df: None,
        p: None,
        status: "not required with two levels".into(),
    };
    if d == 1 {
        return result;
    }
    let scale = (0..d).map(|i| e.get(i, i)).fold(0.0_f64, f64::max);
    if scale <= 0. || !scale.is_finite() {
        result.gg = f64::NAN;
        result.hf = None;
        result.status = "unavailable: no residual contrast variation".into();
        return result;
    }
    let mut normalized = e.clone();
    for v in &mut normalized.data {
        *v /= scale;
    }
    let tr = trace(&normalized);
    let sq: f64 = normalized.data.iter().map(|x| x * x).sum();
    result.gg = (tr * tr / (d as f64 * sq)).clamp(1. / d as f64, 1.);
    let denominator = d as f64 * (df - d as f64 * result.gg);
    result.hf = if denominator > 0. {
        Some((((df + 1.) * d as f64 * result.gg - 2.) / denominator).clamp(1. / d as f64, 1.))
    } else {
        None
    };
    if df_error <= d {
        result.status = "Mauchly unavailable: residual df must exceed contrast dimension".into();
        return result;
    }
    let Some(logdet) = logdet_spd(&normalized) else {
        result.status =
            "Mauchly unavailable: singular or ill-conditioned residual contrasts".into();
        return result;
    };
    let dim = d as f64;
    let log_w = (logdet - dim * (tr / dim).ln()).min(0.);
    let rho = 1. - (2. * dim * dim + dim + 2.) / (6. * dim * df);
    let z = -df * rho * log_w;
    let test_df = dim * (dim + 1.) / 2. - 1.;
    // Second-order correction used by base R mauchly.test.SSD; p is the
    // original response dimension, distinct from the contrast dimension.
    let w2 = (dim + 2.)
        * (dim - 1.)
        * (dim - 2.)
        * (2. * dim.powi(3) + 6. * dim * dim + 3. * n_times as f64 + 2.)
        / (288. * (df * dim * rho).powi(2));
    let p1 = chi_squared_p_value(z, test_df);
    let p2 = chi_squared_p_value(z, test_df + 4.);
    result.w = Some(log_w.exp());
    result.chi2 = Some(z);
    result.df = Some(test_df);
    result.p = Some((p1 + w2 * (p2 - p1)).clamp(0., 1.));
    result.status = "ok".into();
    result
}
fn univariate(
    h: &Matrix,
    e: &Matrix,
    q: usize,
    df_error: usize,
    outcome: &str,
    effect: &str,
    stratum: &str,
    sph: Option<&Sphericity>,
) -> Univariate {
    let ss = trace(h).max(0.);
    let error_ss = trace(e).max(0.);
    let d = h.rows as f64;
    let df1 = q as f64 * d;
    let df2 = df_error as f64 * d;
    let mut row = Univariate {
        outcome: outcome.into(),
        effect: effect.into(),
        stratum: stratum.into(),
        ss,
        error_ss,
        f: None,
        df1,
        df2,
        p: None,
        eta: None,
        gg: None,
        hf: None,
        p_gg: None,
        p_hf: None,
        status: "unavailable: no residual variation".into(),
    };
    if error_ss > 0. && error_ss.is_finite() && ss.is_finite() {
        let f = (ss / q as f64) / (error_ss / df_error as f64);
        row.f = Some(f);
        row.p = Some(fisher_f_p_value(f, df1, df2));
        let scale = ss.max(error_ss);
        row.eta = Some((ss / scale) / (ss / scale + error_ss / scale));
        row.status = "ok".into();
        if let Some(s) = sph {
            if s.gg.is_finite() {
                row.gg = Some(s.gg);
                row.p_gg = Some(fisher_f_p_value(f, df1 * s.gg, df2 * s.gg));
            }
            row.hf = s.hf;
            row.p_hf =
                s.hf.map(|epsilon| fisher_f_p_value(f, df1 * epsilon, df2 * epsilon));
        }
    }
    row
}
fn multivariate(
    h: &Matrix,
    e: &Matrix,
    q: usize,
    df_error: usize,
    effect: &str,
    stratum: &str,
) -> Vec<Multivariate> {
    let computed = crate::manova::calcola_multivariate_stats(h, e, q as f64, df_error as f64);
    match computed {
        Ok(m) => vec![
            (
                "Pillai",
                m.pillai_trace,
                m.pillai_f,
                m.pillai_df1,
                m.pillai_df2,
                m.pillai_p,
            ),
            (
                "Wilks",
                m.wilks_lambda,
                m.wilks_f,
                m.wilks_df1,
                m.wilks_df2,
                m.wilks_p,
            ),
            (
                "Hotelling-Lawley",
                m.hotelling_trace,
                m.hotelling_f,
                m.hotelling_df1,
                m.hotelling_df2,
                m.hotelling_p,
            ),
        ]
        .into_iter()
        .map(|(name, v, f, d1, d2, p)| Multivariate {
            effect: effect.into(),
            stratum: stratum.into(),
            statistic: name.into(),
            value: Some(v),
            f: Some(f),
            df1: Some(d1),
            df2: Some(d2),
            p: Some(p),
            status: "ok".into(),
        })
        .collect(),
        Err(message) => ["Pillai", "Wilks", "Hotelling-Lawley"]
            .iter()
            .map(|name| Multivariate {
                effect: effect.into(),
                stratum: stratum.into(),
                statistic: (*name).into(),
                value: None,
                f: None,
                df1: None,
                df2: None,
                p: None,
                status: format!("unavailable: {message}"),
            })
            .collect(),
    }
}

pub fn analyze(raw: Raw) -> Result<Report, String> {
    if raw.missing != "listwise" && raw.missing != "raise" {
        return Err("missing must be listwise or raise.".into());
    }
    let outcomes: Vec<String> = raw.measures.keys().cloned().collect();
    if outcomes.is_empty() || outcomes.iter().any(|x| x.trim().is_empty()) {
        return Err("Provide named outcomes.".into());
    }
    let first = &raw.measures[&outcomes[0]];
    let t = first.len();
    if t < 2 {
        return Err("Repeated measures require at least two ordered levels.".into());
    }
    let n_input = first[0].len();
    if n_input < 2
        || outcomes.len() * t > 256
        || n_input
            .checked_mul(outcomes.len() * t)
            .is_none_or(|n| n > 10_000_000)
    {
        return Err("Provide at least two subjects; at most 256 outcome-time cells and 10000000 values are supported per model.".into());
    }
    for columns in raw.measures.values() {
        if columns.len() != t || columns.iter().any(|c| c.len() != n_input) {
            return Err("All outcomes must have the same ordered time levels and all columns must have equal subject counts.".into());
        }
    }
    if raw.groups.as_ref().is_some_and(|g| g.len() != n_input)
        || raw.covariates.values().any(|c| c.len() != n_input)
    {
        return Err("Groups and covariates must preserve every subject row.".into());
    }
    if raw.covariates.keys().any(|s| s.trim().is_empty()) {
        return Err("Covariates must have nonempty names.".into());
    }
    if raw
        .measures
        .values()
        .flatten()
        .flatten()
        .chain(raw.covariates.values().flatten())
        .flatten()
        .any(|v| v.is_infinite())
    {
        return Err(
            "Infinite measurements/covariates are invalid; use None or NaN for missing values."
                .into(),
        );
    }
    let levels = raw
        .levels
        .unwrap_or_else(|| (1..=t).map(|i| format!("T{i}")).collect());
    if levels.len() != t
        || levels.iter().any(|s| s.trim().is_empty())
        || levels.iter().collect::<BTreeSet<_>>().len() != t
    {
        return Err(
            "Level labels must be nonempty, unique and match the ordered time columns.".into(),
        );
    }
    let mut included = Vec::new();
    for i in 0..n_input {
        let valid = raw
            .measures
            .values()
            .all(|cols| cols.iter().all(|c| finite_opt(c[i])))
            && raw.covariates.values().all(|c| finite_opt(c[i]))
            && raw
                .groups
                .as_ref()
                .is_none_or(|g| g[i].as_ref().is_some_and(|v| !v.trim().is_empty()));
        if valid {
            included.push(i);
        } else if raw.missing == "raise" {
            return Err(format!(
                "Incomplete subject at zero-based row {i}; missing='raise'."
            ));
        }
    }
    let n = included.len();
    if n < 2 {
        return Err("At least two complete subjects are required.".into());
    }
    let subject_groups: Vec<String> = included
        .iter()
        .map(|i| {
            raw.groups
                .as_ref()
                .map_or("All".into(), |g| g[*i].as_ref().unwrap().trim().to_owned())
        })
        .collect();
    let groups: Vec<String> = subject_groups
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if raw.groups.is_some() && groups.len() < 2 {
        return Err(
            "Provide at least two retained group levels, or omit gruppi for a within-only model."
                .into(),
        );
    }
    if groups
        .iter()
        .any(|g| subject_groups.iter().filter(|s| *s == g).count() < 2)
    {
        return Err("Every retained group must contain at least two complete subjects.".into());
    }
    let mut design = vec![vec![1.; n]];
    let mut effects = vec![("Time".to_string(), vec![0usize])];
    if groups.len() > 1 {
        let start = design.len();
        for group in &groups[..groups.len() - 1] {
            design.push(
                subject_groups
                    .iter()
                    .map(|s| {
                        if s == group {
                            1.
                        } else if s == groups.last().unwrap() {
                            -1.
                        } else {
                            0.
                        }
                    })
                    .collect(),
            );
        }
        effects.push(("Group".into(), (start..design.len()).collect()));
    }
    let mut references = BTreeMap::new();
    for (name, values) in &raw.covariates {
        let retained: Vec<f64> = included.iter().map(|i| values[*i].unwrap()).collect();
        let center = crate::validation::mean(&retained);
        let scale = retained
            .iter()
            .map(|v| (v - center).abs())
            .fold(0.0_f64, f64::max);
        if !scale.is_finite() || scale == 0. {
            return Err(format!(
                "Covariate {name} has no finite variation among complete subjects."
            ));
        }
        references.insert(name.clone(), center);
        effects.push((format!("Covariate:{name}"), vec![design.len()]));
        design.push(retained.iter().map(|x| (x - center) / scale).collect());
    }
    if design.len() > 64 || n <= design.len() {
        return Err("The model requires positive subject residual df and at most 64 between-subject design columns.".into());
    }
    let q = linear::orthonormal(&design, &[])?;
    let df_error = n - design.len();
    // The first O columns are subject averages*sqrt(T); remaining columns are
    // O blocks of T-1 orthonormal Helmert contrasts, in explicit time order.
    let o = outcomes.len();
    let d = t - 1;
    let mut y = Matrix::zeros(n, o * t);
    for (i, &source) in included.iter().enumerate() {
        for (endpoint, name) in outcomes.iter().enumerate() {
            let values: Vec<f64> = raw.measures[name]
                .iter()
                .map(|col| col[source].unwrap())
                .collect();
            y.set(
                i,
                endpoint,
                crate::validation::mean(&values) * (t as f64).sqrt(),
            );
            for k in 0..d {
                let differences =
                    crate::validation::compensated_sum((0..=k).map(|j| values[j] - values[k + 1]));
                y.set(
                    i,
                    o + endpoint * d + k,
                    differences / (((k + 1) * (k + 2)) as f64).sqrt(),
                );
            }
        }
    }
    if y.data.iter().any(|v| !v.is_finite()) {
        return Err("Within-subject transformation exceeds finite range.".into());
    }
    let error = linear::residual_sscp(&y, &q)?;
    let within: Vec<usize> = (o..o * t).collect();
    let between: Vec<usize> = (0..o).collect();
    let mut report = Report {
        n_input,
        included: included.clone(),
        outcomes: outcomes.clone(),
        levels: levels.clone(),
        groups: groups.clone(),
        references,
        error_df: df_error,
        univariate: vec![],
        multivariate: vec![],
        sphericity: vec![],
        descriptives: vec![],
    };
    for (j, name) in outcomes.iter().enumerate() {
        let indices: Vec<usize> = (o + j * d..o + (j + 1) * d).collect();
        report
            .sphericity
            .push(sphericity(&block(&error, &indices), name, df_error, t));
    }
    for (name, columns) in effects {
        let hypothesis = linear::hypothesis_sscp(&y, &design, &columns)?;
        let effect = if name == "Time" {
            name.clone()
        } else {
            format!("Time:{name}")
        };
        report.multivariate.extend(multivariate(
            &block(&hypothesis, &within),
            &block(&error, &within),
            columns.len(),
            df_error,
            &effect,
            "within",
        ));
        for (j, endpoint) in outcomes.iter().enumerate() {
            let indices: Vec<usize> = (o + j * d..o + (j + 1) * d).collect();
            report.univariate.push(univariate(
                &block(&hypothesis, &indices),
                &block(&error, &indices),
                columns.len(),
                df_error,
                endpoint,
                &effect,
                "within",
                Some(&report.sphericity[j]),
            ));
        }
        if name != "Time" {
            report.multivariate.extend(multivariate(
                &block(&hypothesis, &between),
                &block(&error, &between),
                columns.len(),
                df_error,
                &name,
                "between",
            ));
            for (j, endpoint) in outcomes.iter().enumerate() {
                report.univariate.push(univariate(
                    &block(&hypothesis, &[j]),
                    &block(&error, &[j]),
                    columns.len(),
                    df_error,
                    endpoint,
                    &name,
                    "between",
                    None,
                ));
            }
        }
    }
    for name in &outcomes {
        for group in &groups {
            for (time, level) in levels.iter().enumerate() {
                let values: Vec<f64> = included
                    .iter()
                    .zip(&subject_groups)
                    .filter(|(_, g)| *g == group)
                    .map(|(i, _)| raw.measures[name][time][*i].unwrap())
                    .collect();
                let mean = crate::validation::mean(&values);
                let sd = if values.len() > 1 {
                    Some(
                        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                            / (values.len() - 1) as f64)
                            .sqrt(),
                    )
                } else {
                    None
                };
                report.descriptives.push(Descriptive {
                    outcome: name.clone(),
                    group: group.clone(),
                    level: level.clone(),
                    n: values.len(),
                    mean,
                    sd,
                });
            }
        }
    }
    Ok(report)
}
