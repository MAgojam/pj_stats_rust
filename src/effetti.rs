// Dimensioni dell'effetto con intervalli di confidenza: Hedges' g (CI esatto con la t non centrale),
// delta di Cliff (CI di Feng e Cliff) e correlazione rank-biserial (indipendente e appaiata).
use crate::distributions::{ln_gamma, normal_quantile};
use crate::noncentrale::nct_ncp_per_prob;
use crate::validation::{compensated_sum, finite, mean};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn controlla_livello(livello: f64) -> PyResult<()> {
    if !livello.is_finite() || livello <= 0.0 || livello >= 1.0 {
        return Err(PyValueError::new_err(
            "livello must be strictly between 0 and 1.",
        ));
    }
    Ok(())
}

fn varianza(v: &[f64]) -> f64 {
    let m = mean(v);
    compensated_sum(v.iter().map(|x| (x - m) * (x - m))) / (v.len() - 1) as f64
}

/// Fattore di correzione di Hedges: Gamma(df/2) / (sqrt(df/2) Gamma((df-1)/2)).
pub(crate) fn fattore_j(df: f64) -> f64 {
    (ln_gamma(0.5 * df) - ln_gamma(0.5 * (df - 1.0))).exp() / (0.5 * df).sqrt()
}

/// Intervallo esatto del d di Cohen tramite la t non centrale: ncp = d * c con t_obs = d * c.
fn ci_d_noncentrale(d: f64, c: f64, df: f64, livello: f64) -> (f64, f64) {
    let t_obs = d * c;
    let inferiore = nct_ncp_per_prob(t_obs, df, 0.5 + livello / 2.0) / c;
    let superiore = nct_ncp_per_prob(t_obs, df, 0.5 - livello / 2.0) / c;
    (inferiore, superiore)
}

/// d di Cohen e g di Hedges per due campioni indipendenti, con intervallo esatto (t non centrale).
#[pyfunction]
#[pyo3(signature=(g1, g2, livello=0.95))]
pub fn effetto_hedges<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&g1, "g1")?;
    finite(&g2, "g2")?;
    controlla_livello(livello)?;
    let (n1, n2) = (g1.len() as f64, g2.len() as f64);
    if g1.len() < 2 || g2.len() < 2 {
        return Err(PyValueError::new_err(
            "Each group must contain at least 2 observations.",
        ));
    }
    let df = n1 + n2 - 2.0;
    let sp2 = ((n1 - 1.0) * varianza(&g1) + (n2 - 1.0) * varianza(&g2)) / df;
    if !sp2.is_finite() || sp2 <= 0.0 {
        return Err(PyValueError::new_err(
            "The pooled variance must be positive and finite.",
        ));
    }
    let d = (mean(&g1) - mean(&g2)) / sp2.sqrt();
    let j = fattore_j(df);
    let c = (n1 * n2 / (n1 + n2)).sqrt();
    let (d_inf, d_sup) = py.detach(|| ci_d_noncentrale(d, c, df, livello));
    let se_d = ((n1 + n2) / (n1 * n2) + d * d / (2.0 * (n1 + n2))).sqrt();
    let out = PyDict::new(py);
    out.set_item("cohen_d", d)?;
    out.set_item("hedges_g", j * d)?;
    out.set_item("j", j)?;
    out.set_item("se", j * se_d)?;
    out.set_item("ci_lower", j * d_inf)?;
    out.set_item("ci_upper", j * d_sup)?;
    out.set_item("cohen_d_ci_lower", d_inf)?;
    out.set_item("cohen_d_ci_upper", d_sup)?;
    out.set_item("df", df)?;
    out.set_item("n1", g1.len())?;
    out.set_item("n2", g2.len())?;
    out.set_item("conf_level", livello)?;
    out.set_item("ci_method", "noncentral t")?;
    Ok(out)
}

/// d_z di Cohen e g_z di Hedges per campioni appaiati, con intervallo esatto (t non centrale).
#[pyfunction]
#[pyo3(signature=(prima, dopo, livello=0.95))]
pub fn effetto_hedges_appaiato<'py>(
    py: Python<'py>,
    prima: Vec<f64>,
    dopo: Vec<f64>,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&prima, "prima")?;
    finite(&dopo, "dopo")?;
    controlla_livello(livello)?;
    if prima.len() != dopo.len() {
        return Err(PyValueError::new_err(
            "The two paired samples must have the same length.",
        ));
    }
    let n = prima.len();
    if n < 3 {
        return Err(PyValueError::new_err("At least 3 pairs are required."));
    }
    let diff: Vec<f64> = prima.iter().zip(&dopo).map(|(a, b)| a - b).collect();
    let sd = varianza(&diff).sqrt();
    if !sd.is_finite() || sd <= 0.0 {
        return Err(PyValueError::new_err(
            "The paired differences must have positive finite variance.",
        ));
    }
    let nf = n as f64;
    let df = nf - 1.0;
    let dz = mean(&diff) / sd;
    let j = fattore_j(df);
    let c = nf.sqrt();
    let (d_inf, d_sup) = py.detach(|| ci_d_noncentrale(dz, c, df, livello));
    let se_d = (1.0 / nf + dz * dz / (2.0 * df)).sqrt();
    let out = PyDict::new(py);
    out.set_item("cohen_dz", dz)?;
    out.set_item("hedges_gz", j * dz)?;
    out.set_item("j", j)?;
    out.set_item("se", j * se_d)?;
    out.set_item("ci_lower", j * d_inf)?;
    out.set_item("ci_upper", j * d_sup)?;
    out.set_item("cohen_dz_ci_lower", d_inf)?;
    out.set_item("cohen_dz_ci_upper", d_sup)?;
    out.set_item("df", df)?;
    out.set_item("n_pairs", n)?;
    out.set_item("conf_level", livello)?;
    out.set_item("ci_method", "noncentral t")?;
    Ok(out)
}

/// Conteggi di dominanza: per ogni elemento di `a` (n_a) quanti elementi di `b` (ordinati) sono minori e
/// maggiori. Restituisce (somma di d_i., vettore d_i., coppie legate).
fn dominanza(a: &[f64], b_ordinato: &[f64]) -> (Vec<f64>, f64) {
    let nb = b_ordinato.len();
    let mut legate = 0.0;
    let d: Vec<f64> = a
        .iter()
        .map(|x| {
            let minori = b_ordinato.partition_point(|v| v < x);
            let non_maggiori = b_ordinato.partition_point(|v| v <= x);
            legate += (non_maggiori - minori) as f64;
            (minori as f64 - (nb - non_maggiori) as f64) / nb as f64
        })
        .collect();
    (d, legate)
}

struct Cliff {
    delta: f64,
    se: f64,
    ci_lower: f64,
    ci_upper: f64,
    legate: f64,
}

fn cliff_core(g1: &[f64], g2: &[f64], livello: f64) -> Cliff {
    let (n1, n2) = (g1.len() as f64, g2.len() as f64);
    let mut ordinato1 = g1.to_vec();
    let mut ordinato2 = g2.to_vec();
    ordinato1.sort_by(f64::total_cmp);
    ordinato2.sort_by(f64::total_cmp);
    // d_i. = media su j di sign(x_i - y_j); d_.j = media su i di sign(x_i - y_j) = -dominanza di y su x
    let (di, legate) = dominanza(g1, &ordinato2);
    let (dj_negato, _) = dominanza(g2, &ordinato1);
    let dj: Vec<f64> = dj_negato.iter().map(|v| -v).collect();
    let delta = di.iter().sum::<f64>() / n1;
    let somma_i = compensated_sum(di.iter().map(|v| (v - delta) * (v - delta)));
    let somma_j = compensated_sum(dj.iter().map(|v| (v - delta) * (v - delta)));
    // somma (d_ij - d)^2 = (coppie non legate) - n1 n2 d^2, perche' d_ij in {-1, 0, 1}
    let somma_ij = (n1 * n2 - legate) - n1 * n2 * delta * delta;
    let varianza_stimata =
        (n2 * n2 * somma_i + n1 * n1 * somma_j - somma_ij) / (n1 * n2 * (n1 - 1.0) * (n2 - 1.0));
    // Limite inferiore di Cliff per evitare varianze negative
    let minimo = (1.0 - delta * delta) / (n1 * n2 - 1.0);
    let se = varianza_stimata.max(minimo).sqrt();
    let z = normal_quantile(0.5 + livello / 2.0);
    let d2 = delta * delta;
    let radice = ((1.0 - d2).powi(2) + z * z * se * se).sqrt();
    let denominatore = 1.0 - d2 + z * z * se * se;
    let centro = delta - delta * d2;
    if denominatore <= 0.0 {
        // |delta| = 1 con varianza nulla: l'intervallo degenera nel punto stimato.
        return Cliff {
            delta,
            se,
            ci_lower: delta,
            ci_upper: delta,
            legate,
        };
    }
    Cliff {
        delta,
        se,
        ci_lower: ((centro - z * se * radice) / denominatore).max(-1.0),
        ci_upper: ((centro + z * se * radice) / denominatore).min(1.0),
        legate,
    }
}

fn grandezza_cliff(delta: f64) -> &'static str {
    let a = delta.abs();
    if a < 0.147 {
        "negligible"
    } else if a < 0.33 {
        "small"
    } else if a < 0.474 {
        "medium"
    } else {
        "large"
    }
}

/// Delta di Cliff (dominanza stocastica) con intervallo di Feng e Cliff e varianza non distorta.
#[pyfunction]
#[pyo3(signature=(g1, g2, livello=0.95))]
pub fn cliff_delta<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&g1, "g1")?;
    finite(&g2, "g2")?;
    controlla_livello(livello)?;
    if g1.len() < 2 || g2.len() < 2 {
        return Err(PyValueError::new_err(
            "Each group must contain at least 2 observations.",
        ));
    }
    let r = py.detach(|| cliff_core(&g1, &g2, livello));
    let out = PyDict::new(py);
    out.set_item("delta", r.delta)?;
    out.set_item("se", r.se)?;
    out.set_item("ci_lower", r.ci_lower)?;
    out.set_item("ci_upper", r.ci_upper)?;
    out.set_item("prob_superiority", 0.5 * (r.delta + 1.0))?;
    out.set_item("magnitude", grandezza_cliff(r.delta))?;
    out.set_item("tied_pairs", r.legate)?;
    out.set_item("n1", g1.len())?;
    out.set_item("n2", g2.len())?;
    out.set_item("conf_level", livello)?;
    out.set_item("ci_method", "Feng and Cliff")?;
    Ok(out)
}

/// Intervallo con trasformazione di Fisher: tanh(atanh(r) +- z se).
fn ci_fisher(r: f64, se: f64, livello: f64) -> (f64, f64) {
    if r.abs() >= 1.0 {
        return (r, r);
    }
    let z = normal_quantile(0.5 + livello / 2.0);
    let centro = r.atanh();
    ((centro - z * se).tanh(), (centro + z * se).tanh())
}

/// Correlazione rank-biserial per due campioni indipendenti (uguale al delta di Cliff), con intervallo
/// di Fisher e errore standard sotto H0 sqrt((n1 + n2 + 1) / (3 n1 n2)).
#[pyfunction]
#[pyo3(signature=(g1, g2, livello=0.95))]
pub fn rank_biserial<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&g1, "g1")?;
    finite(&g2, "g2")?;
    controlla_livello(livello)?;
    if g1.is_empty() || g2.is_empty() {
        return Err(PyValueError::new_err(
            "Each group must contain at least 1 observation.",
        ));
    }
    let (n1, n2) = (g1.len() as f64, g2.len() as f64);
    let mut ordinato2 = g2.clone();
    ordinato2.sort_by(f64::total_cmp);
    let (di, _) = dominanza(&g1, &ordinato2);
    let r = di.iter().sum::<f64>() / n1;
    let se = ((n1 + n2 + 1.0) / (3.0 * n1 * n2)).sqrt();
    let (inferiore, superiore) = ci_fisher(r, se, livello);
    let out = PyDict::new(py);
    out.set_item("r_rb", r)?;
    out.set_item("se", se)?;
    out.set_item("ci_lower", inferiore)?;
    out.set_item("ci_upper", superiore)?;
    out.set_item("n1", g1.len())?;
    out.set_item("n2", g2.len())?;
    out.set_item("conf_level", livello)?;
    out.set_item("ci_method", "Fisher z")?;
    Ok(out)
}

/// Correlazione rank-biserial per dati appaiati: (W+ - W-) / (W+ + W-) sui ranghi delle differenze non
/// nulle (prima - dopo), con intervallo di Fisher e errore standard sqrt((2n^3 + 3n^2 + n) / 6) / (n(n+1)/2).
#[pyfunction]
#[pyo3(signature=(prima, dopo, livello=0.95))]
pub fn rank_biserial_appaiato<'py>(
    py: Python<'py>,
    prima: Vec<f64>,
    dopo: Vec<f64>,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&prima, "prima")?;
    finite(&dopo, "dopo")?;
    controlla_livello(livello)?;
    if prima.len() != dopo.len() {
        return Err(PyValueError::new_err(
            "The two paired samples must have the same length.",
        ));
    }
    let mut diff: Vec<(f64, bool)> = prima
        .iter()
        .zip(&dopo)
        .map(|(a, b)| a - b)
        .filter(|d| *d != 0.0)
        .map(|d| (d.abs(), d > 0.0))
        .collect();
    let n = diff.len();
    if n == 0 {
        return Err(PyValueError::new_err("All differences are zero."));
    }
    diff.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut w_piu, mut w_meno) = (0.0, 0.0);
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && diff[j + 1].0 == diff[i].0 {
            j += 1;
        }
        let rango = (i + j + 2) as f64 / 2.0;
        for (_, positivo) in &diff[i..=j] {
            if *positivo {
                w_piu += rango;
            } else {
                w_meno += rango;
            }
        }
        i = j + 1;
    }
    let nf = n as f64;
    let r = (w_piu - w_meno) / (w_piu + w_meno);
    let se = ((2.0 * nf.powi(3) + 3.0 * nf * nf + nf) / 6.0).sqrt() / (nf * (nf + 1.0) / 2.0);
    let (inferiore, superiore) = ci_fisher(r, se, livello);
    let out = PyDict::new(py);
    out.set_item("r_rb", r)?;
    out.set_item("se", se)?;
    out.set_item("ci_lower", inferiore)?;
    out.set_item("ci_upper", superiore)?;
    out.set_item("w_plus", w_piu)?;
    out.set_item("w_minus", w_meno)?;
    out.set_item("n", n)?;
    out.set_item("conf_level", livello)?;
    out.set_item("ci_method", "Fisher z")?;
    let _ = py;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn j_di_hedges_valori_noti() {
        // J(df=10) = 1 - 3/(4*10 - 1) approssimato: valore esatto 0.9227...
        assert!((fattore_j(10.0) - 0.9227).abs() < 1e-3);
        assert!(fattore_j(1000.0) > 0.999);
    }

    #[test]
    fn cliff_separazione_completa() {
        let r = cliff_core(&[5.0, 6.0, 7.0], &[1.0, 2.0, 3.0], 0.95);
        assert_eq!(r.delta, 1.0);
        assert!(r.ci_upper <= 1.0 && r.ci_lower >= 0.0 && r.ci_lower.is_finite());
    }
}
