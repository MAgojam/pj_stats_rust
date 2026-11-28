// Test e misure per tabelle di contingenza: Fisher esatto 2x2 (con odds ratio condizionale), McNemar,
// chi-quadro con correzione di Yates, test G (rapporto di verosimiglianza, correzione di Williams) e
// misure di associazione. La funzione `contingenza` di batch.rs (Pearson) resta invariata.
use crate::distributions::{betainc, chi_squared_p_value, normal_quantile};
use crate::validation::compensated_sum;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

const MAX_CONTEGGIO: f64 = 9007199254740991.0;
// Lunghezza massima del supporto ipergeometrico del test di Fisher.
const MAX_SUPPORTO: f64 = 10_000_000.0;
// Limite del logaritmo dell'odds ratio nelle ricerche di radici (exp(700) e' ancora finito).
const LIMITE_LOG: f64 = 700.0;

struct Tabella {
    r: usize,
    c: usize,
    righe: Vec<f64>,
    colonne: Vec<f64>,
    n: f64,
}

fn leggi_tabella(
    conteggi: &[Vec<f64>],
    solo_2x2: bool,
    margini_positivi: bool,
) -> PyResult<Tabella> {
    let r = conteggi.len();
    let c = conteggi.first().map_or(0, Vec::len);
    if r < 2 || c < 2 || conteggi.iter().any(|riga| riga.len() != c) {
        return Err(PyValueError::new_err(
            "conteggi must be a rectangular table with at least 2 rows and 2 columns.",
        ));
    }
    if solo_2x2 && (r != 2 || c != 2) {
        return Err(PyValueError::new_err("conteggi must be a 2x2 table."));
    }
    if conteggi
        .iter()
        .flatten()
        .any(|x| !x.is_finite() || *x < 0.0 || x.fract() != 0.0 || *x > MAX_CONTEGGIO)
    {
        return Err(PyValueError::new_err(
            "Counts must be finite nonnegative exact integers.",
        ));
    }
    let righe: Vec<f64> = conteggi.iter().map(|riga| riga.iter().sum()).collect();
    let colonne: Vec<f64> = (0..c)
        .map(|j| conteggi.iter().map(|riga| riga[j]).sum())
        .collect();
    let n: f64 = righe.iter().sum();
    if n > MAX_CONTEGGIO {
        return Err(PyValueError::new_err(
            "Total counts must fit exactly in f64.",
        ));
    }
    if margini_positivi && righe.iter().chain(&colonne).any(|v| *v <= 0.0) {
        return Err(PyValueError::new_err("Every margin must be positive."));
    }
    Ok(Tabella {
        r,
        c,
        righe,
        colonne,
        n,
    })
}

fn attesi(t: &Tabella) -> Vec<Vec<f64>> {
    (0..t.r)
        .map(|i| (0..t.c).map(|j| t.righe[i] / t.n * t.colonne[j]).collect())
        .collect()
}

fn minimo_e_celle_piccole(attesi: &[Vec<f64>]) -> (f64, usize) {
    let minimo = attesi
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    (
        minimo,
        attesi.iter().flatten().filter(|e| **e < 5.0).count(),
    )
}

// ---------------------------------------------------------------- Fisher esatto

/// Distribuzione ipergeometrica non centrale condizionata ai margini (pesi normalizzati).
struct Ipergeometrica {
    lo: f64,
    logw: Vec<f64>,
}

impl Ipergeometrica {
    fn nuova(a: f64, b: f64, c: f64, d: f64) -> PyResult<Self> {
        let (m, n, k) = (a + c, b + d, a + b);
        let lo = (k - n).max(0.0);
        let hi = k.min(m);
        if hi - lo + 1.0 > MAX_SUPPORTO {
            return Err(PyValueError::new_err(
                "Fisher exact test supports at most 10000000 possible tables.",
            ));
        }
        let lunghezza = (hi - lo) as usize + 1;
        // Rapporti fra probabilita' adiacenti, con costante arbitraria.
        // Sottrarre log-Gamma enormi perde precisione con margini grandi
        // anche quando il supporto effettivo contiene solo poche celle.
        let mut logw = Vec::with_capacity(lunghezza);
        logw.push(0.0);
        for i in 1..lunghezza {
            let s = lo + (i - 1) as f64;
            let rapporto = (m - s).ln() + (k - s).ln() - (s + 1.0).ln() - (n - k + s + 1.0).ln();
            logw.push(logw[i - 1] + rapporto);
        }
        Ok(Self { lo, logw })
    }

    fn hi(&self) -> f64 {
        self.lo + (self.logw.len() - 1) as f64
    }

    /// Pesi normalizzati per log(odds ratio) = log_t; con log_t = 0 e' l'ipergeometrica centrale.
    fn pesi(&self, log_t: f64, out: &mut Vec<f64>) {
        out.clear();
        let mut massimo = f64::NEG_INFINITY;
        for (i, w) in self.logw.iter().enumerate() {
            let v = w + log_t * (self.lo + i as f64);
            if v > massimo {
                massimo = v;
            }
            out.push(v);
        }
        for v in out.iter_mut() {
            *v = (*v - massimo).exp();
        }
        let somma = compensated_sum(out.iter().copied());
        for v in out.iter_mut() {
            *v /= somma;
        }
    }

    fn media(&self, log_t: f64, buffer: &mut Vec<f64>) -> f64 {
        self.pesi(log_t, buffer);
        compensated_sum(
            buffer
                .iter()
                .enumerate()
                .map(|(i, w)| (self.lo + i as f64) * w),
        )
    }

    fn coda_inferiore(&self, log_t: f64, indice: usize, buffer: &mut Vec<f64>) -> f64 {
        self.pesi(log_t, buffer);
        compensated_sum(buffer[..=indice].iter().copied())
    }

    fn coda_superiore(&self, log_t: f64, indice: usize, buffer: &mut Vec<f64>) -> f64 {
        self.pesi(log_t, buffer);
        compensated_sum(buffer[indice..].iter().copied())
    }
}

/// Radice di una funzione crescente f(log_t) = bersaglio per bisezione; +-inf se fuori dal limite.
fn radice_crescente(mut f: impl FnMut(f64) -> f64, bersaglio: f64) -> f64 {
    let (mut basso, mut alto) = (-LIMITE_LOG, LIMITE_LOG);
    if f(basso) > bersaglio {
        return f64::NEG_INFINITY;
    }
    if f(alto) < bersaglio {
        return f64::INFINITY;
    }
    for _ in 0..300 {
        let medio = 0.5 * (basso + alto);
        if medio == basso || medio == alto {
            break;
        }
        if f(medio) < bersaglio {
            basso = medio;
        } else {
            alto = medio;
        }
    }
    0.5 * (basso + alto)
}

struct RisultatoFisher {
    p_value: f64,
    odds_ratio: f64,
    ci_lower: f64,
    ci_upper: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Alternativa {
    DueCode,
    Minore,
    Maggiore,
}

fn fisher_core(ip: &Ipergeometrica, x: f64, alt: Alternativa, livello: f64) -> RisultatoFisher {
    let indice = (x - ip.lo) as usize;
    let (lo, hi) = (ip.lo, ip.hi());
    let mut buffer = Vec::with_capacity(ip.logw.len());
    ip.pesi(0.0, &mut buffer);
    let p_value = match alt {
        Alternativa::Minore => compensated_sum(buffer[..=indice].iter().copied()),
        Alternativa::Maggiore => compensated_sum(buffer[indice..].iter().copied()),
        // Stessa tolleranza relativa di R: tavole con probabilita' <= quella osservata (1 + 1e-7).
        Alternativa::DueCode => {
            let soglia = buffer[indice] * (1.0 + 1e-7);
            compensated_sum(buffer.iter().copied().filter(|d| *d <= soglia))
        }
    }
    .min(1.0);
    let esponenziale = |log_t: f64| {
        if log_t == f64::NEG_INFINITY {
            0.0
        } else if log_t == f64::INFINITY {
            f64::INFINITY
        } else {
            log_t.exp()
        }
    };
    let odds_ratio = if x == lo {
        0.0
    } else if x == hi {
        f64::INFINITY
    } else {
        esponenziale(radice_crescente(|t| ip.media(t, &mut buffer), x))
    };
    // Limite superiore: P_t(X <= x) = alpha; limite inferiore: P_t(X >= x) = alpha.
    let superiore = |alpha: f64, buffer: &mut Vec<f64>| {
        if x == hi {
            f64::INFINITY
        } else {
            esponenziale(radice_crescente(
                |t| -ip.coda_inferiore(t, indice, buffer),
                -alpha,
            ))
        }
    };
    let inferiore = |alpha: f64, buffer: &mut Vec<f64>| {
        if x == lo {
            0.0
        } else {
            esponenziale(radice_crescente(
                |t| ip.coda_superiore(t, indice, buffer),
                alpha,
            ))
        }
    };
    let a = 1.0 - livello;
    let (ci_lower, ci_upper) = match alt {
        Alternativa::Minore => (0.0, superiore(a, &mut buffer)),
        Alternativa::Maggiore => (inferiore(a, &mut buffer), f64::INFINITY),
        Alternativa::DueCode => (
            inferiore(a / 2.0, &mut buffer),
            superiore(a / 2.0, &mut buffer),
        ),
    };
    RisultatoFisher {
        p_value,
        odds_ratio,
        ci_lower,
        ci_upper,
    }
}

/// Test esatto di Fisher per una tabella 2x2 con odds ratio condizionale (MLE) e intervallo esatto.
#[pyfunction]
#[pyo3(signature=(conteggi, alternativa="two-sided", livello=0.95))]
pub fn fisher_esatto<'py>(
    py: Python<'py>,
    conteggi: Vec<Vec<f64>>,
    alternativa: &str,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t = leggi_tabella(&conteggi, true, true)?;
    let alt = match alternativa.to_lowercase().as_str() {
        "two-sided" => Alternativa::DueCode,
        "less" => Alternativa::Minore,
        "greater" => Alternativa::Maggiore,
        _ => {
            return Err(PyValueError::new_err(
                "alternativa: two-sided, less or greater.",
            ));
        }
    };
    if !livello.is_finite() || livello <= 0.0 || livello >= 1.0 {
        return Err(PyValueError::new_err(
            "livello must be strictly between 0 and 1.",
        ));
    }
    let (a, b, c, d) = (
        conteggi[0][0],
        conteggi[0][1],
        conteggi[1][0],
        conteggi[1][1],
    );
    let ip = Ipergeometrica::nuova(a, b, c, d)?;
    let risultato = py.detach(|| fisher_core(&ip, a, alt, livello));
    let campionario = if b * c == 0.0 {
        if a * d == 0.0 {
            f64::NAN
        } else {
            f64::INFINITY
        }
    } else {
        a * d / (b * c)
    };
    let out = PyDict::new(py);
    out.set_item("p_value", risultato.p_value)?;
    out.set_item("odds_ratio", risultato.odds_ratio)?;
    out.set_item("ci_lower", risultato.ci_lower)?;
    out.set_item("ci_upper", risultato.ci_upper)?;
    out.set_item("sample_odds_ratio", campionario)?;
    out.set_item("alternative", alternativa.to_lowercase())?;
    out.set_item("conf_level", livello)?;
    out.set_item("n", t.n)?;
    out.set_item(
        "method",
        "Fisher exact test; conditional MLE odds ratio with exact confidence interval",
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- McNemar

/// Test di McNemar per dati appaiati (tabella 2x2): chi-quadro asintotico (con correzione di
/// continuita' opzionale) e p-value esatto binomiale bilaterale.
#[pyfunction]
#[pyo3(signature=(conteggi, correzione=true))]
pub fn mcnemar<'py>(
    py: Python<'py>,
    conteggi: Vec<Vec<f64>>,
    correzione: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = leggi_tabella(&conteggi, true, false)?;
    let (b, c) = (conteggi[0][1], conteggi[1][0]);
    let discordanti = b + c;
    if discordanti == 0.0 {
        return Err(PyValueError::new_err(
            "McNemar test requires at least one discordant pair.",
        ));
    }
    let differenza = (b - c).abs();
    let correzione_applicata = correzione && differenza != 0.0;
    let statistica =
        (differenza - if correzione_applicata { 1.0 } else { 0.0 }).powi(2) / discordanti;
    let minimo = b.min(c);
    let p_esatto = if b == c {
        1.0
    } else {
        (2.0 * betainc(discordanti - minimo, minimo + 1.0, 0.5)).min(1.0)
    };
    let out = PyDict::new(py);
    out.set_item("statistic", statistica)?;
    out.set_item("df", 1)?;
    out.set_item("p_value", chi_squared_p_value(statistica, 1.0))?;
    out.set_item("p_exact", p_esatto)?;
    out.set_item("b", b)?;
    out.set_item("c", c)?;
    out.set_item("n_discordant", discordanti)?;
    out.set_item("n", t.n)?;
    out.set_item("correction", correzione_applicata)?;
    out.set_item(
        "method",
        if correzione_applicata {
            "McNemar chi-square with continuity correction"
        } else {
            "McNemar chi-square without continuity correction"
        },
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- Yates

/// Chi-quadro di Pearson con correzione di continuita' di Yates per una tabella 2x2.
#[pyfunction]
pub fn chi2_yates<'py>(py: Python<'py>, conteggi: Vec<Vec<f64>>) -> PyResult<Bound<'py, PyDict>> {
    let t = leggi_tabella(&conteggi, true, true)?;
    let e = attesi(&t);
    let mut chi2 = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            // La correzione non puo' superare lo scarto (come in R): min(0.5, |O - E|).
            let scarto = (conteggi[i][j] - e[i][j]).abs();
            let corretto = scarto - scarto.min(0.5);
            chi2 += corretto * corretto / e[i][j];
        }
    }
    let (minimo, piccole) = minimo_e_celle_piccole(&e);
    let out = PyDict::new(py);
    out.set_item("chi2", chi2)?;
    out.set_item("df", 1)?;
    out.set_item("p_value", chi_squared_p_value(chi2, 1.0))?;
    out.set_item("n", t.n)?;
    out.set_item("expected", e)?;
    out.set_item("min_expected", minimo)?;
    out.set_item("cells_expected_lt5", piccole)?;
    out.set_item(
        "method",
        "Pearson chi-square with Yates continuity correction",
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- Test G

/// Test G di indipendenza (rapporto di verosimiglianza) per tabelle r x c, con correzione di Williams opzionale.
#[pyfunction]
#[pyo3(signature=(conteggi, williams=false))]
pub fn g_test<'py>(
    py: Python<'py>,
    conteggi: Vec<Vec<f64>>,
    williams: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let t = leggi_tabella(&conteggi, false, true)?;
    let e = attesi(&t);
    let df = (t.r - 1) * (t.c - 1);
    let mut termini = Vec::with_capacity(t.r * t.c);
    for i in 0..t.r {
        for j in 0..t.c {
            let o = conteggi[i][j];
            if o > 0.0 {
                termini.push(o * (o / e[i][j]).ln());
            }
        }
    }
    let g_grezzo = (2.0 * compensated_sum(termini.into_iter())).max(0.0);
    let q = if williams {
        let somma_righe: f64 = t.righe.iter().map(|v| 1.0 / v).sum();
        let somma_colonne: f64 = t.colonne.iter().map(|v| 1.0 / v).sum();
        1.0 + (t.n * somma_righe - 1.0) * (t.n * somma_colonne - 1.0) / (6.0 * t.n * df as f64)
    } else {
        1.0
    };
    let g = g_grezzo / q;
    let (minimo, piccole) = minimo_e_celle_piccole(&e);
    let out = PyDict::new(py);
    out.set_item("g", g)?;
    out.set_item("df", df)?;
    out.set_item("p_value", chi_squared_p_value(g, df as f64))?;
    out.set_item("n", t.n)?;
    out.set_item("williams_q", q)?;
    out.set_item("expected", e)?;
    out.set_item("min_expected", minimo)?;
    out.set_item("cells_expected_lt5", piccole)?;
    out.set_item(
        "method",
        if williams {
            "G-test of independence with Williams correction"
        } else {
            "G-test of independence (likelihood ratio)"
        },
    )?;
    Ok(out)
}

// ---------------------------------------------------------------- Associazione

/// Misure di associazione per tabelle r x c (Cramer V, V corretto di Bergsma, coefficiente di
/// contingenza) e, per le 2x2, phi, odds ratio, rischio relativo e differenza di rischio con
/// intervalli di Wald. Le righe sono i gruppi e la prima colonna e' l'evento. Se una cella e'
/// zero, odds ratio e rischio relativo usano la correzione di Haldane-Anscombe (+0.5 a ogni cella).
#[pyfunction]
#[pyo3(signature=(conteggi, livello=0.95))]
pub fn associazione_tabella<'py>(
    py: Python<'py>,
    conteggi: Vec<Vec<f64>>,
    livello: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if !livello.is_finite() || livello <= 0.0 || livello >= 1.0 {
        return Err(PyValueError::new_err(
            "livello must be strictly between 0 and 1.",
        ));
    }
    let t = leggi_tabella(&conteggi, false, true)?;
    let e = attesi(&t);
    let mut chi2 = 0.0;
    for i in 0..t.r {
        for j in 0..t.c {
            chi2 += (conteggi[i][j] - e[i][j]).powi(2) / e[i][j];
        }
    }
    let minimo_dim = (t.r - 1).min(t.c - 1) as f64;
    let out = PyDict::new(py);
    out.set_item("chi2", chi2)?;
    out.set_item("df", (t.r - 1) * (t.c - 1))?;
    out.set_item("n", t.n)?;
    out.set_item("cramers_v", (chi2 / (t.n * minimo_dim)).sqrt())?;
    // Bergsma (2013): correzione del bias; con n = 1 non e' definita.
    if t.n > 1.0 {
        let phi2 = (chi2 / t.n - ((t.r - 1) * (t.c - 1)) as f64 / (t.n - 1.0)).max(0.0);
        let r_corr = t.r as f64 - ((t.r - 1) as f64).powi(2) / (t.n - 1.0);
        let c_corr = t.c as f64 - ((t.c - 1) as f64).powi(2) / (t.n - 1.0);
        let divisore = (r_corr - 1.0).min(c_corr - 1.0);
        out.set_item(
            "cramers_v_corrected",
            if divisore > 0.0 {
                (phi2 / divisore).sqrt()
            } else {
                f64::NAN
            },
        )?;
    } else {
        out.set_item("cramers_v_corrected", f64::NAN)?;
    }
    out.set_item("contingency_coefficient", (chi2 / (chi2 + t.n)).sqrt())?;
    if t.r == 2 && t.c == 2 {
        let (a, b, c, d) = (
            conteggi[0][0],
            conteggi[0][1],
            conteggi[1][0],
            conteggi[1][1],
        );
        let z = normal_quantile(0.5 + livello / 2.0);
        let phi = (a * d - b * c) / (t.righe[0] * t.righe[1] * t.colonne[0] * t.colonne[1]).sqrt();
        out.set_item("phi", phi)?;
        let zero = a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0;
        let (ca, cb, cc, cd) = if zero {
            (a + 0.5, b + 0.5, c + 0.5, d + 0.5)
        } else {
            (a, b, c, d)
        };
        let log_or = (ca * cd / (cb * cc)).ln();
        let se_or = (1.0 / ca + 1.0 / cb + 1.0 / cc + 1.0 / cd).sqrt();
        out.set_item("odds_ratio", log_or.exp())?;
        out.set_item("or_ci_lower", (log_or - z * se_or).exp())?;
        out.set_item("or_ci_upper", (log_or + z * se_or).exp())?;
        let (r1, r2) = (ca + cb, cc + cd);
        let log_rr = ((ca / r1) / (cc / r2)).ln();
        let se_rr = (1.0 / ca - 1.0 / r1 + 1.0 / cc - 1.0 / r2).sqrt();
        out.set_item("risk_ratio", log_rr.exp())?;
        out.set_item("rr_ci_lower", (log_rr - z * se_rr).exp())?;
        out.set_item("rr_ci_upper", (log_rr + z * se_rr).exp())?;
        let (p1, p2) = (a / t.righe[0], c / t.righe[1]);
        let se_rd = (p1 * (1.0 - p1) / t.righe[0] + p2 * (1.0 - p2) / t.righe[1]).sqrt();
        out.set_item("risk_difference", p1 - p2)?;
        out.set_item("rd_ci_lower", (p1 - p2 - z * se_rd).max(-1.0))?;
        out.set_item("rd_ci_upper", (p1 - p2 + z * se_rd).min(1.0))?;
        out.set_item("continuity_added", zero)?;
    }
    out.set_item("conf_level", livello)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fisher_tabella_classica() {
        // Tea tasting: [[3,1],[1,3]] -> p bilaterale 17/35, unilaterale destro 17/70 = 0.2428571...
        let ip = Ipergeometrica::nuova(3.0, 1.0, 1.0, 3.0).unwrap();
        let due = fisher_core(&ip, 3.0, Alternativa::DueCode, 0.95);
        assert!((due.p_value - 17.0 / 35.0).abs() < 1e-11);
        let dx = fisher_core(&ip, 3.0, Alternativa::Maggiore, 0.95);
        assert!((dx.p_value - 17.0 / 70.0).abs() < 1e-11);
        assert!((due.odds_ratio - 6.408319658199674).abs() < 1e-9);
    }

    #[test]
    fn pesi_sommano_a_uno() {
        let ip = Ipergeometrica::nuova(12.0, 5.0, 3.0, 20.0).unwrap();
        let mut v = Vec::new();
        for log_t in [-5.0, 0.0, 2.5, 40.0] {
            ip.pesi(log_t, &mut v);
            assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn bordi_del_supporto() {
        let ip = Ipergeometrica::nuova(2.0, 0.0, 0.0, 3.0).unwrap();
        let r = fisher_core(&ip, 2.0, Alternativa::DueCode, 0.95);
        assert!(r.odds_ratio.is_infinite() && r.ci_upper.is_infinite());
        assert!((r.p_value - 0.1).abs() < 1e-11);
    }
}
