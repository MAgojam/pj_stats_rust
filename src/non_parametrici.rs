// Test non parametrici autonomi: Wilcoxon signed-rank (con distribuzione esatta senza ties per n <= 50),
// Kruskal-Wallis con post-hoc di Dunn e correzione p-value, e correlazione tau di Kendall (tau-b / tau-c).
use crate::batch::correggi_p;
use crate::distributions::{chi_squared_p_value, normal_two_tailed_p};
use crate::validation::finite;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

#[derive(Clone, Copy, PartialEq)]
enum Alternativa {
    DueCode,
    Maggiore,
    Minore,
}

fn parse_alternativa(s: &str) -> PyResult<Alternativa> {
    match s.to_lowercase().as_str() {
        "two-sided" => Ok(Alternativa::DueCode),
        "greater" => Ok(Alternativa::Maggiore),
        "less" => Ok(Alternativa::Minore),
        _ => Err(PyValueError::new_err(
            "alternativa must be 'two-sided', 'greater', or 'less'.",
        )),
    }
}

/// Distribuzione esatta di W+ sotto H0 per n ranghi distinti 1..=n (programmazione dinamica).
fn wilcoxon_exact_p(n: usize, w_plus: usize, alt: Alternativa) -> f64 {
    let max_sum = n * (n + 1) / 2;
    let mut counts = vec![0.0_f64; max_sum + 1];
    counts[0] = 1.0;
    for r in 1..=n {
        for s in (r..=max_sum).rev() {
            counts[s] += counts[s - r];
        }
    }
    let total = 2.0_f64.powi(n as i32);
    match alt {
        Alternativa::Maggiore => (counts[w_plus..].iter().sum::<f64>() / total).min(1.0),
        Alternativa::Minore => (counts[..=w_plus].iter().sum::<f64>() / total).min(1.0),
        Alternativa::DueCode => {
            let w_min = w_plus.min(max_sum - w_plus);
            let tail: f64 = counts[..=w_min].iter().sum();
            (2.0 * tail / total).min(1.0)
        }
    }
}

/// Test dei ranghi con segno di Wilcoxon per un campione o due campioni appaiati.
/// `zero_method`: "wilcox" (esclude gli zeri, default) oppure "pratt" (include gli zeri nei ranghi).
#[pyfunction]
#[pyo3(signature=(x, y=None, alternativa="two-sided", zero_method="wilcox", correzione=true))]
pub fn wilcoxon_signed_rank<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Option<Vec<f64>>,
    alternativa: &str,
    zero_method: &str,
    correzione: bool,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&x, "x")?;
    let alt = parse_alternativa(alternativa)?;
    let zm = zero_method.to_lowercase();
    if zm != "wilcox" && zm != "pratt" {
        return Err(PyValueError::new_err(
            "zero_method must be 'wilcox' or 'pratt'.",
        ));
    }
    let diff: Vec<f64> = match y {
        Some(ref yv) => {
            if yv.len() != x.len() {
                return Err(PyValueError::new_err("x and y must have the same length."));
            }
            finite(yv, "y")?;
            x.iter().zip(yv).map(|(a, b)| a - b).collect()
        }
        None => x.clone(),
    };
    if diff.is_empty() {
        return Err(PyValueError::new_err("Input must not be empty."));
    }

    let n_tot = diff.len();
    let (stat, w_plus, w_minus, p_val, n_eff, exact) = py.detach(|| {
        let mut items: Vec<(f64, i8)> = if zm == "wilcox" {
            diff.iter()
                .filter(|&&d| d != 0.0)
                .map(|&d| (d.abs(), if d > 0.0 { 1 } else { -1 }))
                .collect()
        } else {
            diff.iter()
                .map(|&d| {
                    let s = if d > 0.0 {
                        1
                    } else if d < 0.0 {
                        -1
                    } else {
                        0
                    };
                    (d.abs(), s)
                })
                .collect()
        };

        let n_nz = diff.iter().filter(|&&d| d != 0.0).count();
        if n_nz == 0 {
            return Err(PyValueError::new_err(
                "All differences are zero; Wilcoxon signed-rank test is undefined.",
            ));
        }

        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        let m = items.len();
        let mut w_pos = 0.0;
        let mut w_neg = 0.0;
        let mut tie_sum = 0.0;
        let mut has_ties = false;
        let mut i = 0;
        while i < m {
            let mut j = i;
            while j + 1 < m && items[j + 1].0 == items[i].0 {
                j += 1;
            }
            let t = (j - i + 1) as f64;
            if t > 1.0 {
                has_ties = true;
                tie_sum += t * t * t - t;
            }
            let mid_rank = (i + j + 2) as f64 / 2.0;
            for item in &items[i..=j] {
                if item.1 > 0 {
                    w_pos += mid_rank;
                } else if item.1 < 0 {
                    w_neg += mid_rank;
                }
            }
            i = j + 1;
        }

        let stat = match alt {
            Alternativa::DueCode => w_pos.min(w_neg),
            _ => w_pos,
        };

        let n_zero = m - n_nz;
        let can_exact = zm == "wilcox" && !has_ties && n_nz <= 50;
        let (p_val, exact) = if can_exact {
            (wilcoxon_exact_p(n_nz, w_pos.round() as usize, alt), true)
        } else {
            let mf = m as f64;
            let mean_w = mf * (mf + 1.0) / 4.0
                - if zm == "pratt" {
                    (n_zero * (n_zero + 1)) as f64 / 4.0
                } else {
                    0.0
                };
            let var_w = (mf * (mf + 1.0) * (2.0 * mf + 1.0)
                - if zm == "pratt" {
                    (n_zero * (n_zero + 1) * (2 * n_zero + 1)) as f64
                } else {
                    0.0
                }
                - tie_sum / 2.0)
                / 24.0;
            if var_w <= 0.0 {
                (1.0, false)
            } else {
                let sd = var_w.sqrt();
                let cc = if correzione { 0.5 } else { 0.0 };
                let p = match alt {
                    Alternativa::DueCode => {
                        let d = ((w_pos - mean_w).abs() - cc).max(0.0);
                        normal_two_tailed_p(d / sd)
                    }
                    Alternativa::Maggiore => {
                        let z = (w_pos - mean_w - cc) / sd;
                        0.5 * normal_two_tailed_p(z) * if z >= 0.0 { 1.0 } else { -1.0 }
                            + if z >= 0.0 { 0.0 } else { 1.0 }
                    }
                    Alternativa::Minore => {
                        let z = (w_pos - mean_w + cc) / sd;
                        let tail = 0.5 * normal_two_tailed_p(z);
                        if z <= 0.0 { tail } else { 1.0 - tail }
                    }
                };
                (p.clamp(0.0, 1.0), false)
            }
        };

        Ok((stat, w_pos, w_neg, p_val, n_nz, exact))
    })?;

    let out = PyDict::new(py);
    out.set_item("statistic", stat)?;
    out.set_item("w_plus", w_plus)?;
    out.set_item("w_minus", w_minus)?;
    out.set_item("p_value", p_val)?;
    out.set_item("n", n_tot)?;
    out.set_item("n_effective", n_eff)?;
    out.set_item("exact", exact)?;
    out.set_item("alternative", alternativa.to_lowercase())?;
    out.set_item("method", "Wilcoxon signed-rank test")?;
    Ok(out)
}

struct KwDati {
    h: f64,
    df: f64,
    p_value: f64,
    n_tot: usize,
    mean_ranks: Vec<f64>,
    ns: Vec<usize>,
    tie_sum: f64,
}

fn kruskal_core(gruppi: &[Vec<f64>]) -> PyResult<KwDati> {
    let k = gruppi.len();
    if k < 2 {
        return Err(PyValueError::new_err(
            "Kruskal-Wallis test requires at least 2 groups.",
        ));
    }
    let mut n_tot = 0usize;
    let mut ns = Vec::with_capacity(k);
    for (idx, g) in gruppi.iter().enumerate() {
        if g.is_empty() {
            return Err(PyValueError::new_err(format!(
                "Group {} is empty.",
                idx + 1
            )));
        }
        finite(g, "gruppi")?;
        n_tot += g.len();
        ns.push(g.len());
    }

    let mut tutti: Vec<(f64, usize)> = Vec::with_capacity(n_tot);
    for (idx, g) in gruppi.iter().enumerate() {
        for &v in g {
            tutti.push((v, idx));
        }
    }
    tutti.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut rank_sums = vec![0.0; k];
    let mut tie_sum = 0.0;
    let mut i = 0;
    while i < n_tot {
        let mut j = i;
        while j + 1 < n_tot && tutti[j + 1].0 == tutti[i].0 {
            j += 1;
        }
        let t = (j - i + 1) as f64;
        if t > 1.0 {
            tie_sum += t.powi(3) - t;
        }
        let mid = (i + j + 2) as f64 / 2.0;
        for &(_, grp) in &tutti[i..=j] {
            rank_sums[grp] += mid;
        }
        i = j + 1;
    }

    let nf = n_tot as f64;
    let tie_factor = 1.0 - tie_sum / (nf.powi(3) - nf);
    if tie_factor <= 0.0 {
        return Err(PyValueError::new_err(
            "All values are identical; Kruskal-Wallis test is undefined.",
        ));
    }
    let sum_r2_n: f64 = rank_sums
        .iter()
        .zip(&ns)
        .map(|(r, &ni)| r * r / ni as f64)
        .sum();
    let h_raw = 12.0 / (nf * (nf + 1.0)) * sum_r2_n - 3.0 * (nf + 1.0);
    let h = (h_raw / tie_factor).max(0.0);
    let df = (k - 1) as f64;
    let p_value = chi_squared_p_value(h, df);
    let mean_ranks: Vec<f64> = rank_sums
        .iter()
        .zip(&ns)
        .map(|(r, &ni)| r / ni as f64)
        .collect();

    Ok(KwDati {
        h,
        df,
        p_value,
        n_tot,
        mean_ranks,
        ns,
        tie_sum,
    })
}

fn dunn_pairs<'py>(
    py: Python<'py>,
    kw: &KwDati,
    nomi: Option<&[String]>,
    correzione_p: &str,
) -> PyResult<Bound<'py, PyList>> {
    let k = kw.ns.len();
    let nf = kw.n_tot as f64;
    let base_var = nf * (nf + 1.0) / 12.0 - kw.tie_sum / (12.0 * (nf - 1.0));
    let mut pairs: Vec<(usize, usize, f64, f64)> = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            let se = (base_var * (1.0 / kw.ns[i] as f64 + 1.0 / kw.ns[j] as f64)).sqrt();
            let z = if se > 0.0 {
                (kw.mean_ranks[i] - kw.mean_ranks[j]) / se
            } else {
                0.0
            };
            let p = normal_two_tailed_p(z);
            pairs.push((i, j, z, p));
        }
    }
    let raw_ps: Vec<Option<f64>> = pairs.iter().map(|t| Some(t.3)).collect();
    let adj_ps = correggi_p(py, raw_ps, correzione_p)?;

    let list = PyList::empty(py);
    for ((i, j, z, p), p_adj) in pairs.into_iter().zip(adj_ps) {
        let row = PyDict::new(py);
        let g1 = nomi
            .map(|v| v[i].clone())
            .unwrap_or_else(|| format!("G{}", i + 1));
        let g2 = nomi
            .map(|v| v[j].clone())
            .unwrap_or_else(|| format!("G{}", j + 1));
        row.set_item("group1", g1)?;
        row.set_item("group2", g2)?;
        row.set_item("z", z)?;
        row.set_item("p_value", p)?;
        row.set_item("p_adjusted", p_adj.unwrap_or(f64::NAN))?;
        list.append(row)?;
    }
    Ok(list)
}

/// Test di Kruskal-Wallis autonomo su k >= 2 gruppi, con opzionale post-hoc di Dunn.
#[pyfunction]
#[pyo3(signature=(gruppi, nomi=None, post_hoc=false, correzione_p="holm"))]
pub fn kruskal_wallis<'py>(
    py: Python<'py>,
    gruppi: Vec<Vec<f64>>,
    nomi: Option<Vec<String>>,
    post_hoc: bool,
    correzione_p: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(ref v) = nomi
        && v.len() != gruppi.len()
    {
        return Err(PyValueError::new_err(
            "nomi must match the number of groups.",
        ));
    }
    let kw = py.detach(|| kruskal_core(&gruppi))?;
    let nf = kw.n_tot as f64;
    let kf = kw.ns.len() as f64;
    let epsilon_sq = kw.h * (nf + 1.0) / (nf * nf - 1.0);
    let eta_sq_h = ((kw.h - kf + 1.0) / (nf - kf)).max(0.0);

    let out = PyDict::new(py);
    out.set_item("statistic", kw.h)?;
    out.set_item("df", kw.df)?;
    out.set_item("p_value", kw.p_value)?;
    out.set_item("n", kw.n_tot)?;
    out.set_item("n_groups", kw.ns.len())?;
    out.set_item("epsilon_squared", epsilon_sq)?;
    out.set_item("eta_squared_h", eta_sq_h)?;
    out.set_item("mean_ranks", kw.mean_ranks.clone())?;
    out.set_item("method", "Kruskal-Wallis rank sum test")?;
    if post_hoc {
        let ph = dunn_pairs(py, &kw, nomi.as_deref(), correzione_p)?;
        out.set_item("post_hoc", ph)?;
        out.set_item("p_adjust_method", correzione_p)?;
    }
    Ok(out)
}

/// Test post-hoc di Dunn a coppie con correzione per confronti multipli ("holm", "bonferroni", "bh", "none").
#[pyfunction]
#[pyo3(signature=(gruppi, nomi=None, correzione_p="holm"))]
pub fn dunn_posthoc<'py>(
    py: Python<'py>,
    gruppi: Vec<Vec<f64>>,
    nomi: Option<Vec<String>>,
    correzione_p: &str,
) -> PyResult<Bound<'py, PyList>> {
    if let Some(ref v) = nomi
        && v.len() != gruppi.len()
    {
        return Err(PyValueError::new_err(
            "nomi must match the number of groups.",
        ));
    }
    let kw = py.detach(|| kruskal_core(&gruppi))?;
    dunn_pairs(py, &kw, nomi.as_deref(), correzione_p)
}

/// Correlazione dei ranghi tau di Kendall (variante "b" o "c") con z-test asintotico e p-value.
#[pyfunction]
#[pyo3(signature=(x, y, variante="b"))]
pub fn kendall_tau<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    variante: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length."));
    }
    let n = x.len();
    if n < 2 {
        return Err(PyValueError::new_err(
            "Kendall's tau requires at least 2 pairs.",
        ));
    }
    finite(&x, "x")?;
    finite(&y, "y")?;
    let var = variante.to_lowercase();
    if var != "b" && var != "c" {
        return Err(PyValueError::new_err("variante must be 'b' or 'c'."));
    }

    let (tau, z, p_val, conc, disc) = py.detach(|| {
        let mut conc: u64 = 0;
        let mut disc: u64 = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                // Il segno dipende dall'ordine, non dal prodotto delle
                // differenze, che puo' andare in underflow o overflow.
                if (x[i] > x[j] && y[i] > y[j]) || (x[i] < x[j] && y[i] < y[j]) {
                    conc += 1;
                } else if (x[i] > x[j] && y[i] < y[j]) || (x[i] < x[j] && y[i] > y[j]) {
                    disc += 1;
                }
            }
        }

        let tie_groups = |vals: &[f64]| -> Vec<f64> {
            let mut s = vals.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            let mut groups = Vec::new();
            let mut i = 0;
            while i < s.len() {
                let mut j = i;
                while j + 1 < s.len() && s[j + 1] == s[i] {
                    j += 1;
                }
                if j > i {
                    groups.push((j - i + 1) as f64);
                }
                i = j + 1;
            }
            groups
        };

        let tx = tie_groups(&x);
        let ty = tie_groups(&y);
        let nf = n as f64;
        let n0 = nf * (nf - 1.0) / 2.0;
        let n1: f64 = tx.iter().map(|t| t * (t - 1.0) / 2.0).sum();
        let n2: f64 = ty.iter().map(|u| u * (u - 1.0) / 2.0).sum();

        if n1 >= n0 || n2 >= n0 {
            return Err(PyValueError::new_err(
                "At least one variable is constant; Kendall's tau is undefined.",
            ));
        }

        let s_stat = conc as f64 - disc as f64;
        let tau = if var == "b" {
            s_stat / ((n0 - n1) * (n0 - n2)).sqrt()
        } else {
            // tau-c: m = min(unique(x), unique(y))
            let unique_count = |vals: &[f64]| -> usize {
                let mut s = vals.to_vec();
                s.sort_by(|a, b| a.total_cmp(b));
                s.dedup();
                s.len()
            };
            let m = unique_count(&x).min(unique_count(&y)) as f64;
            (2.0 * m * s_stat) / (nf * nf * (m - 1.0))
        };

        let v0 = nf * (nf - 1.0) * (2.0 * nf + 5.0);
        let vt: f64 = tx.iter().map(|t| t * (t - 1.0) * (2.0 * t + 5.0)).sum();
        let vu: f64 = ty.iter().map(|u| u * (u - 1.0) * (2.0 * u + 5.0)).sum();
        let v1 = (tx.iter().map(|t| t * (t - 1.0)).sum::<f64>())
            * (ty.iter().map(|u| u * (u - 1.0)).sum::<f64>())
            / (2.0 * nf * (nf - 1.0));
        let v2 = if n > 2 {
            (tx.iter().map(|t| t * (t - 1.0) * (t - 2.0)).sum::<f64>())
                * (ty.iter().map(|u| u * (u - 1.0) * (u - 2.0)).sum::<f64>())
                / (9.0 * nf * (nf - 1.0) * (nf - 2.0))
        } else {
            0.0
        };
        let var_s = (v0 - vt - vu) / 18.0 + v1 + v2;
        let z = if var_s > 0.0 {
            s_stat / var_s.sqrt()
        } else {
            0.0
        };
        let p_val = normal_two_tailed_p(z);
        Ok((tau, z, p_val, conc, disc))
    })?;

    let out = PyDict::new(py);
    out.set_item("tau", tau)?;
    out.set_item("z", z)?;
    out.set_item("p_value", p_val)?;
    out.set_item("n", n)?;
    out.set_item("concordant", conc)?;
    out.set_item("discordant", disc)?;
    out.set_item("variant", var)?;
    out.set_item("method", "Kendall's rank correlation tau")?;
    Ok(out)
}
