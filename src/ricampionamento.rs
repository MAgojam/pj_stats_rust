// Ricampionamento: test di permutazione (due campioni, dati appaiati, correlazione) con enumerazione
// esatta quando e' piccola, e bootstrap per confronti (differenza di medie/mediane, rapporto di medie)
// e per la correlazione. Calcolo parallelo con thread standard; ogni replica ha un generatore derivato da
// (seed, indice), quindi il risultato non dipende dal numero di thread.
use crate::bootstrap::SplitMix64;
use crate::bootstrap_ci::{riempi_parallelo, scegli_thread};
use crate::descriptives::calcola_quantili_ordinati;
use crate::distributions::{normal_cdf, normal_quantile};
use crate::validation::{compensated_sum, finite, mean};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

// Numero massimo di combinazioni enumerate in modo esatto con la modalita' automatica.
const MAX_ESATTO: f64 = 200_000.0;
// Con esatto=True si accettano fino a questo numero di combinazioni.
const MAX_ESATTO_FORZATO: f64 = 5_000_000.0;
const MAX_SEGNI_ESATTI: usize = 20;
const MAX_N_PERMUTAZIONI_CORR: usize = 8;
const MAX_N_JACK_GENERICO: usize = 20_000;
const MAX_LAVORO: usize = 1_000_000_000;

#[derive(Clone, Copy, PartialEq)]
enum Alt {
    Due,
    Maggiore,
    Minore,
}

fn parse_alt(s: &str) -> PyResult<Alt> {
    match s.to_lowercase().as_str() {
        "two-sided" => Ok(Alt::Due),
        "greater" => Ok(Alt::Maggiore),
        "less" => Ok(Alt::Minore),
        _ => Err(PyValueError::new_err(
            "alternativa must be 'two-sided', 'greater', or 'less'.",
        )),
    }
}

/// La statistica permutata e' estrema almeno quanto quella osservata (con tolleranza numerica).
fn estremo(alt: Alt, valore: f64, osservata: f64, tol: f64) -> bool {
    match alt {
        Alt::Due => valore.abs() >= osservata.abs() - tol,
        Alt::Maggiore => valore >= osservata - tol,
        Alt::Minore => valore <= osservata + tol,
    }
}

fn rng_replica(seed: u64, r: usize) -> SplitMix64 {
    let base = seed.wrapping_add((r as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
    SplitMix64::new(SplitMix64::new(base).next_u64())
}

fn mediana(v: &mut [f64]) -> f64 {
    let n = v.len();
    let (sotto, centro, _) = v.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *centro
    } else {
        let inferiore = sotto.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        inferiore * 0.5 + *centro * 0.5
    }
}

#[derive(Clone, Copy, PartialEq)]
enum StatDue {
    DiffMedie,
    DiffMediane,
    RapportoMedie,
}

impl StatDue {
    fn parse(nome: &str) -> Option<Self> {
        match nome {
            "diff_medie" => Some(Self::DiffMedie),
            "diff_mediane" => Some(Self::DiffMediane),
            "rapporto_medie" => Some(Self::RapportoMedie),
            _ => None,
        }
    }

    fn eval(self, a: &mut [f64], b: &mut [f64]) -> f64 {
        match self {
            Self::DiffMedie => mean(a) - mean(b),
            Self::DiffMediane => mediana(a) - mediana(b),
            Self::RapportoMedie => mean(a) / mean(b),
        }
    }
}

fn combinazioni(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut r = 1.0_f64;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
        if r > 1e15 {
            return f64::INFINITY;
        }
    }
    r.round()
}

/// Prossima combinazione in ordine lessicografico; false se era l'ultima.
fn prossima(idx: &mut [usize], n: usize) -> bool {
    let k = idx.len();
    let mut i = k;
    while i > 0 {
        i -= 1;
        if idx[i] < n - k + i {
            idx[i] += 1;
            for j in (i + 1)..k {
                idx[j] = idx[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

fn controlla_n_perm(n_perm: usize) -> PyResult<()> {
    if !(10..=10_000_000).contains(&n_perm) {
        return Err(PyValueError::new_err(
            "n_perm must be between 10 and 10000000.",
        ));
    }
    Ok(())
}

fn riempi_esito<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    conteggio: usize,
    totale: usize,
    esatto: bool,
) -> PyResult<()> {
    let _ = py;
    let (p, se) = if esatto {
        (conteggio as f64 / totale as f64, 0.0)
    } else {
        // Correzione di Phipson e Smyth: la permutazione osservata conta come una delle permutazioni.
        let p = (conteggio as f64 + 1.0) / (totale as f64 + 1.0);
        (p, (p * (1.0 - p) / totale as f64).sqrt())
    };
    out.set_item("p_value", p.min(1.0))?;
    out.set_item("p_se", se)?;
    out.set_item("n_perm", totale)?;
    out.set_item("exact", esatto)?;
    Ok(())
}

// ---------------------------------------------------------------- permutazione, due campioni

#[allow(clippy::too_many_arguments)]
fn permutazione_due_core(
    pooled: &[f64],
    n1: usize,
    stat: StatDue,
    alt: Alt,
    osservata: f64,
    tol: f64,
    esatto: bool,
    n_perm: usize,
    seed: u64,
    thread: usize,
) -> (usize, usize) {
    let n = pooled.len();
    if esatto {
        let mut idx: Vec<usize> = (0..n1).collect();
        let mut in1 = vec![false; n];
        let (mut conteggio, mut totale) = (0usize, 0usize);
        let mut a = Vec::with_capacity(n1);
        let mut b = Vec::with_capacity(n - n1);
        loop {
            in1.iter_mut().for_each(|v| *v = false);
            for &i in &idx {
                in1[i] = true;
            }
            a.clear();
            b.clear();
            for (i, &v) in pooled.iter().enumerate() {
                if in1[i] {
                    a.push(v);
                } else {
                    b.push(v);
                }
            }
            let s = stat.eval(&mut a, &mut b);
            totale += 1;
            if estremo(alt, s, osservata, tol) {
                conteggio += 1;
            }
            if !prossima(&mut idx, n) {
                break;
            }
        }
        return (conteggio, totale);
    }
    let mut stime = vec![0.0; n_perm];
    riempi_parallelo(&mut stime, thread, |r, buf| {
        let mut rng = rng_replica(seed, r);
        buf.clear();
        buf.extend_from_slice(pooled);
        for i in 0..n1 {
            let j = i + rng.index(n - i);
            buf.swap(i, j);
        }
        let (a, b) = buf.split_at_mut(n1);
        stat.eval(a, b)
    });
    let conteggio = stime
        .iter()
        .filter(|s| estremo(alt, **s, osservata, tol))
        .count();
    (conteggio, n_perm)
}

/// Test di permutazione per due campioni indipendenti (differenza di medie o di mediane).
/// Enumerazione esatta delle partizioni se sono al massimo 200000 (o con esatto=True), altrimenti
/// Monte Carlo parallelo con p-value corretto (conteggio + 1) / (n_perm + 1).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(g1, g2, statistica="diff_medie", n_perm=10000, alternativa="two-sided", seed=123456789, n_thread=None, esatto=None))]
pub fn test_permutazione<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
    statistica: &str,
    n_perm: usize,
    alternativa: &str,
    seed: u64,
    n_thread: Option<usize>,
    esatto: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&g1, "g1")?;
    finite(&g2, "g2")?;
    let (n1, n2) = (g1.len(), g2.len());
    if n1 < 2 || n2 < 2 {
        return Err(PyValueError::new_err(
            "Each group must contain at least 2 observations.",
        ));
    }
    let stat = match StatDue::parse(statistica) {
        Some(s) if s != StatDue::RapportoMedie => s,
        _ => {
            return Err(PyValueError::new_err(
                "statistica: diff_medie or diff_mediane.",
            ));
        }
    };
    let alt = parse_alt(alternativa)?;
    controlla_n_perm(n_perm)?;
    let n = n1 + n2;
    let combo = combinazioni(n, n1);
    let usa_esatto = match esatto {
        Some(true) => {
            if combo > MAX_ESATTO_FORZATO {
                return Err(PyValueError::new_err(
                    "Too many partitions for an exact test; use esatto=False.",
                ));
            }
            true
        }
        Some(false) => false,
        None => combo <= MAX_ESATTO,
    };
    let thread = scegli_thread(n_thread, n * n_perm)?;
    let mut pooled = g1.clone();
    pooled.extend_from_slice(&g2);
    let osservata = stat.eval(&mut g1.clone(), &mut g2.clone());
    let minimo = pooled.iter().copied().fold(f64::INFINITY, f64::min);
    let massimo = pooled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tol = 1e-12 * (massimo - minimo).max(f64::MIN_POSITIVE);
    let (conteggio, totale) = py.detach(|| {
        permutazione_due_core(
            &pooled, n1, stat, alt, osservata, tol, usa_esatto, n_perm, seed, thread,
        )
    });
    let out = PyDict::new(py);
    out.set_item("statistic", osservata)?;
    out.set_item("statistic_name", statistica)?;
    riempi_esito(py, &out, conteggio, totale, usa_esatto)?;
    out.set_item("alternative", alternativa.to_lowercase())?;
    out.set_item("n1", n1)?;
    out.set_item("n2", n2)?;
    out.set_item("seed", seed)?;
    out.set_item("n_thread", thread)?;
    Ok(out)
}

// ---------------------------------------------------------------- permutazione, dati appaiati

fn valore_appaiato(
    media_stat: bool,
    nz: &[f64],
    n_zeri: usize,
    buf: &mut Vec<f64>,
    negativo: impl Fn(usize) -> bool,
) -> f64 {
    let con_segno = nz
        .iter()
        .enumerate()
        .map(|(i, v)| if negativo(i) { -v } else { *v });
    if media_stat {
        compensated_sum(con_segno) / (nz.len() + n_zeri) as f64
    } else {
        buf.clear();
        buf.extend(con_segno);
        buf.extend(std::iter::repeat_n(0.0, n_zeri));
        mediana(buf)
    }
}

/// Test di permutazione per dati appaiati (inversione casuale dei segni delle differenze prima - dopo).
/// Esatto se le differenze non nulle sono al massimo 20 (2^20 combinazioni di segni).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(prima, dopo, statistica="media", n_perm=10000, alternativa="two-sided", seed=123456789, n_thread=None, esatto=None))]
pub fn test_permutazione_appaiato<'py>(
    py: Python<'py>,
    prima: Vec<f64>,
    dopo: Vec<f64>,
    statistica: &str,
    n_perm: usize,
    alternativa: &str,
    seed: u64,
    n_thread: Option<usize>,
    esatto: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&prima, "prima")?;
    finite(&dopo, "dopo")?;
    if prima.len() != dopo.len() {
        return Err(PyValueError::new_err(
            "The two paired samples must have the same length.",
        ));
    }
    if prima.len() < 2 {
        return Err(PyValueError::new_err("At least 2 pairs are required."));
    }
    let media_stat = match statistica {
        "media" => true,
        "mediana" => false,
        _ => return Err(PyValueError::new_err("statistica: media or mediana.")),
    };
    let alt = parse_alt(alternativa)?;
    controlla_n_perm(n_perm)?;
    let diff: Vec<f64> = prima.iter().zip(&dopo).map(|(a, b)| a - b).collect();
    let nz: Vec<f64> = diff.iter().copied().filter(|d| *d != 0.0).collect();
    let n_zeri = diff.len() - nz.len();
    let m = nz.len();
    if m == 0 {
        return Err(PyValueError::new_err("All differences are zero."));
    }
    let usa_esatto = match esatto {
        Some(true) => {
            if m > 24 {
                return Err(PyValueError::new_err(
                    "Too many sign patterns for an exact test; use esatto=False.",
                ));
            }
            true
        }
        Some(false) => false,
        None => m <= MAX_SEGNI_ESATTI,
    };
    let thread = scegli_thread(n_thread, diff.len() * n_perm)?;
    let massimo = diff.iter().fold(0.0_f64, |a, d| a.max(d.abs()));
    let tol = 1e-12 * massimo.max(f64::MIN_POSITIVE);
    let mut buffer = Vec::new();
    let osservata = valore_appaiato(media_stat, &nz, n_zeri, &mut buffer, |_| false);
    let (conteggio, totale) = py.detach(|| {
        if usa_esatto {
            let mut buf = Vec::new();
            let (mut conteggio, mut totale) = (0usize, 0usize);
            for maschera in 0u64..(1u64 << m) {
                let s = valore_appaiato(media_stat, &nz, n_zeri, &mut buf, |i| {
                    (maschera >> i) & 1 == 1
                });
                totale += 1;
                if estremo(alt, s, osservata, tol) {
                    conteggio += 1;
                }
            }
            (conteggio, totale)
        } else {
            let mut stime = vec![0.0; n_perm];
            riempi_parallelo(&mut stime, thread, |r, buf| {
                let mut rng = rng_replica(seed, r);
                let segni: Vec<bool> = {
                    let mut bit = 0u64;
                    (0..m)
                        .map(|i| {
                            if i % 64 == 0 {
                                bit = rng.next_u64();
                            }
                            (bit >> (i % 64)) & 1 == 1
                        })
                        .collect()
                };
                valore_appaiato(media_stat, &nz, n_zeri, buf, |i| segni[i])
            });
            let conteggio = stime
                .iter()
                .filter(|s| estremo(alt, **s, osservata, tol))
                .count();
            (conteggio, n_perm)
        }
    });
    let out = PyDict::new(py);
    out.set_item("statistic", osservata)?;
    out.set_item("statistic_name", statistica)?;
    riempi_esito(py, &out, conteggio, totale, usa_esatto)?;
    out.set_item("alternative", alternativa.to_lowercase())?;
    out.set_item("n_pairs", diff.len())?;
    out.set_item("n_nonzero", m)?;
    out.set_item("seed", seed)?;
    out.set_item("n_thread", thread)?;
    Ok(out)
}

// ---------------------------------------------------------------- permutazione, correlazione

/// Ranghi con media dei ranghi per i valori uguali.
fn ranghi_medi(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut ordine: Vec<usize> = (0..n).collect();
    ordine.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && v[ordine[j + 1]] == v[ordine[i]] {
            j += 1;
        }
        let rango = (i + j + 2) as f64 / 2.0;
        for &k in &ordine[i..=j] {
            r[k] = rango;
        }
        i = j + 1;
    }
    r
}

fn centra(v: &[f64]) -> Vec<f64> {
    let m = mean(v);
    v.iter().map(|x| x - m).collect()
}

/// Test di permutazione per la correlazione (Pearson o Spearman): rimescola y rispetto a x.
/// Esatto se n <= 8 (n! permutazioni), altrimenti Monte Carlo parallelo.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(x, y, n_perm=10000, alternativa="two-sided", seed=123456789, n_thread=None, metodo="pearson", esatto=None))]
pub fn test_permutazione_correlazione<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    n_perm: usize,
    alternativa: &str,
    seed: u64,
    n_thread: Option<usize>,
    metodo: &str,
    esatto: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&x, "x")?;
    finite(&y, "y")?;
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length."));
    }
    let n = x.len();
    if n < 3 {
        return Err(PyValueError::new_err("At least 3 pairs are required."));
    }
    let alt = parse_alt(alternativa)?;
    controlla_n_perm(n_perm)?;
    let metodo = metodo.to_lowercase();
    let (xs, ys) = match metodo.as_str() {
        "pearson" => (x.clone(), y.clone()),
        "spearman" => (ranghi_medi(&x), ranghi_medi(&y)),
        _ => return Err(PyValueError::new_err("metodo: pearson or spearman.")),
    };
    let xc = centra(&xs);
    let yc = centra(&ys);
    let sxx: f64 = xc.iter().map(|v| v * v).sum();
    let syy: f64 = yc.iter().map(|v| v * v).sum();
    if sxx <= 0.0 || syy <= 0.0 {
        return Err(PyValueError::new_err("x and y must not be constant."));
    }
    let scala = (sxx * syy).sqrt();
    let correlazione =
        |u: &[f64]| -> f64 { compensated_sum(xc.iter().zip(u).map(|(a, b)| a * b)) / scala };
    let osservata = correlazione(&yc);
    let usa_esatto = match esatto {
        Some(true) => {
            if n > 9 {
                return Err(PyValueError::new_err(
                    "Too many permutations for an exact test; use esatto=False.",
                ));
            }
            true
        }
        Some(false) => false,
        None => n <= MAX_N_PERMUTAZIONI_CORR,
    };
    let thread = scegli_thread(n_thread, n * n_perm)?;
    let tol = 1e-12;
    let (conteggio, totale) = py.detach(|| {
        if usa_esatto {
            // Algoritmo di Heap per generare tutte le permutazioni di y
            let mut u = yc.clone();
            let mut c = vec![0usize; n];
            let (mut conteggio, mut totale) = (0usize, 0usize);
            let mut conta = |u: &[f64]| {
                totale += 1;
                if estremo(alt, correlazione(u), osservata, tol) {
                    conteggio += 1;
                }
            };
            conta(&u);
            let mut i = 0;
            while i < n {
                if c[i] < i {
                    if i % 2 == 0 {
                        u.swap(0, i);
                    } else {
                        u.swap(c[i], i);
                    }
                    conta(&u);
                    c[i] += 1;
                    i = 0;
                } else {
                    c[i] = 0;
                    i += 1;
                }
            }
            (conteggio, totale)
        } else {
            let mut stime = vec![0.0; n_perm];
            riempi_parallelo(&mut stime, thread, |r, buf| {
                let mut rng = rng_replica(seed, r);
                buf.clear();
                buf.extend_from_slice(&yc);
                for i in (1..n).rev() {
                    let j = rng.index(i + 1);
                    buf.swap(i, j);
                }
                correlazione(buf)
            });
            let conteggio = stime
                .iter()
                .filter(|s| estremo(alt, **s, osservata, tol))
                .count();
            (conteggio, n_perm)
        }
    });
    let out = PyDict::new(py);
    out.set_item("statistic", osservata)?;
    out.set_item("statistic_name", format!("{metodo} r"))?;
    riempi_esito(py, &out, conteggio, totale, usa_esatto)?;
    out.set_item("alternative", alternativa.to_lowercase())?;
    out.set_item("n", n)?;
    out.set_item("seed", seed)?;
    out.set_item("n_thread", thread)?;
    Ok(out)
}

// ---------------------------------------------------------------- intervalli bootstrap

struct Intervallo {
    inferiore: f64,
    superiore: f64,
    bca: Option<(f64, f64, f64, f64)>,
}

/// Intervallo percentile, basic o BCa dalle stime bootstrap (che vengono ordinate).
fn calcola_intervallo(
    stime: &mut [f64],
    originale: f64,
    alpha: f64,
    metodo: &str,
    jack: &[f64],
) -> Result<Intervallo, String> {
    let b = stime.len() as f64;
    let sotto = stime.iter().filter(|v| **v < originale).count();
    let uguali = stime.iter().filter(|v| **v == originale).count();
    stime.sort_by(f64::total_cmp);
    let livelli = [alpha / 2.0, 1.0 - alpha / 2.0];
    match metodo {
        "percentile" => {
            let q = calcola_quantili_ordinati(stime, &livelli);
            Ok(Intervallo {
                inferiore: q[0],
                superiore: q[1],
                bca: None,
            })
        }
        "basic" => {
            let q = calcola_quantili_ordinati(stime, &livelli);
            Ok(Intervallo {
                inferiore: 2.0 * originale - q[1],
                superiore: 2.0 * originale - q[0],
                bca: None,
            })
        }
        _ => {
            let proporzione = (sotto as f64 + 0.5 * uguali as f64) / b;
            if proporzione <= 0.0 || proporzione >= 1.0 {
                return Err("BCa is undefined: the original estimate lies outside the bootstrap distribution; use metodo='percentile'.".into());
            }
            let z0 = normal_quantile(proporzione);
            let media_jack = mean(jack);
            let numeratore = compensated_sum(jack.iter().map(|v| (media_jack - v).powi(3)));
            let denominatore = compensated_sum(jack.iter().map(|v| (media_jack - v).powi(2)));
            let a = if denominatore > 0.0 {
                numeratore / (6.0 * denominatore.powf(1.5))
            } else {
                0.0
            };
            let livello = |z: f64| -> Result<f64, String> {
                let u = z0 + z;
                let den = 1.0 - a * u;
                if !den.is_finite() || den <= 0.0 {
                    return Err(
                        "BCa adjustment is undefined for these data; use metodo='percentile'."
                            .into(),
                    );
                }
                Ok(normal_cdf(z0 + u / den).clamp(0.0, 1.0))
            };
            let p1 = livello(normal_quantile(alpha / 2.0))?;
            let p2 = livello(normal_quantile(1.0 - alpha / 2.0))?;
            let q = calcola_quantili_ordinati(stime, &[p1, p2]);
            Ok(Intervallo {
                inferiore: q[0],
                superiore: q[1],
                bca: Some((z0, a, p1, p2)),
            })
        }
    }
}

fn controlla_bootstrap(n_reps: usize, alpha: f64, metodo: &str) -> PyResult<String> {
    if !(2..=1_000_000).contains(&n_reps) {
        return Err(PyValueError::new_err(
            "n_reps must be between 2 and 1000000.",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(PyValueError::new_err(
            "alpha must be strictly between 0 and 1.",
        ));
    }
    let metodo = metodo.to_lowercase();
    if !["percentile", "basic", "bca"].contains(&metodo.as_str()) {
        return Err(PyValueError::new_err("metodo: percentile, basic or bca."));
    }
    Ok(metodo)
}

fn scrivi_bootstrap<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    stime: &[f64],
    originale: f64,
    iv: &Intervallo,
    metodo: &str,
    alpha: f64,
) -> PyResult<()> {
    let _ = py;
    let centro = mean(stime);
    let n = stime.len();
    let se = (compensated_sum(stime.iter().map(|v| (v - centro) * (v - centro))) / (n - 1) as f64)
        .sqrt();
    out.set_item("metodo", metodo)?;
    out.set_item("stima_originale", originale)?;
    out.set_item("stima_bootstrap", centro)?;
    out.set_item("bias", centro - originale)?;
    out.set_item("se_bootstrap", se)?;
    out.set_item("ci_lower", iv.inferiore)?;
    out.set_item("ci_upper", iv.superiore)?;
    out.set_item("alpha", alpha)?;
    out.set_item("n_ricampionamenti", n)?;
    if let Some((z0, a, p1, p2)) = iv.bca {
        out.set_item("z0", z0)?;
        out.set_item("accelerazione", a)?;
        out.set_item("alpha_inferiore", p1)?;
        out.set_item("alpha_superiore", p2)?;
    }
    Ok(())
}

// ---------------------------------------------------------------- bootstrap, due campioni

fn stime_bootstrap_due(
    g1: &[f64],
    g2: &[f64],
    stat: StatDue,
    n_reps: usize,
    seed: u64,
    thread: usize,
) -> Vec<f64> {
    let (n1, n2) = (g1.len(), g2.len());
    let mut stime = vec![0.0; n_reps];
    riempi_parallelo(&mut stime, thread, |r, buf| {
        let mut rng = rng_replica(seed, r);
        buf.clear();
        buf.extend((0..n1).map(|_| g1[rng.index(n1)]));
        buf.extend((0..n2).map(|_| g2[rng.index(n2)]));
        let (a, b) = buf.split_at_mut(n1);
        stat.eval(a, b)
    });
    stime
}

/// Stime leave-one-out su tutte le osservazioni dei due gruppi (formula chiusa per le statistiche
/// basate sulle medie, ricalcolo per la differenza di mediane).
fn jackknife_due(g1: &[f64], g2: &[f64], stat: StatDue, thread: usize) -> Vec<f64> {
    let (n1, n2) = (g1.len(), g2.len());
    if stat != StatDue::DiffMediane {
        let (m1, m2) = (mean(g1), mean(g2));
        let combina = |a: f64, b: f64| {
            if stat == StatDue::DiffMedie {
                a - b
            } else {
                a / b
            }
        };
        let mut v = Vec::with_capacity(n1 + n2);
        v.extend(
            g1.iter()
                .map(|x| combina(m1 + (m1 - x) / (n1 - 1) as f64, m2)),
        );
        v.extend(
            g2.iter()
                .map(|x| combina(m1, m2 + (m2 - x) / (n2 - 1) as f64)),
        );
        return v;
    }
    let mut v = vec![0.0; n1 + n2];
    riempi_parallelo(&mut v, thread, |i, buf| {
        buf.clear();
        if i < n1 {
            buf.extend(
                g1.iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i)
                    .map(|(_, x)| *x),
            );
            buf.extend_from_slice(g2);
            let (a, b) = buf.split_at_mut(n1 - 1);
            stat.eval(a, b)
        } else {
            let esclusa = i - n1;
            buf.extend_from_slice(g1);
            buf.extend(
                g2.iter()
                    .enumerate()
                    .filter(|(k, _)| *k != esclusa)
                    .map(|(_, x)| *x),
            );
            let (a, b) = buf.split_at_mut(n1);
            stat.eval(a, b)
        }
    });
    v
}

/// Bootstrap per confronti tra due gruppi indipendenti (ricampionamento stratificato per gruppo):
/// differenza di medie, differenza di mediane o rapporto di medie, con intervalli percentile, basic o BCa.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(g1, g2, statistica="diff_medie", n_reps=10000, alpha=0.05, seed=123456789, metodo="bca", n_thread=None))]
pub fn bootstrap_confronto<'py>(
    py: Python<'py>,
    g1: Vec<f64>,
    g2: Vec<f64>,
    statistica: &str,
    n_reps: usize,
    alpha: f64,
    seed: u64,
    metodo: &str,
    n_thread: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&g1, "g1")?;
    finite(&g2, "g2")?;
    let (n1, n2) = (g1.len(), g2.len());
    if n1 < 2 || n2 < 2 {
        return Err(PyValueError::new_err(
            "Each group must contain at least 2 observations.",
        ));
    }
    let stat = StatDue::parse(statistica).ok_or_else(|| {
        PyValueError::new_err("statistica: diff_medie, diff_mediane or rapporto_medie.")
    })?;
    let metodo = controlla_bootstrap(n_reps, alpha, metodo)?;
    let bca = metodo == "bca";
    if (n1 + n2).checked_mul(n_reps).is_none_or(|l| l > MAX_LAVORO) {
        return Err(PyValueError::new_err(
            "Bootstrap exceeds 1000000000 sampled values; reduce data size or n_reps.",
        ));
    }
    if bca && stat == StatDue::DiffMediane && n1 + n2 > MAX_N_JACK_GENERICO {
        return Err(PyValueError::new_err(format!(
            "BCa for the median difference supports at most {MAX_N_JACK_GENERICO} observations; use metodo='percentile'."
        )));
    }
    let thread = scegli_thread(n_thread, (n1 + n2) * n_reps)?;
    let originale = stat.eval(&mut g1.clone(), &mut g2.clone());
    let (mut stime, jack) = py.detach(|| {
        let s = stime_bootstrap_due(&g1, &g2, stat, n_reps, seed, thread);
        let j = if bca {
            jackknife_due(&g1, &g2, stat, thread)
        } else {
            Vec::new()
        };
        (s, j)
    });
    py.check_signals()?;
    if !originale.is_finite() || stime.iter().chain(jack.iter()).any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "Bootstrap estimates exceed finite range.",
        ));
    }
    let iv = calcola_intervallo(&mut stime, originale, alpha, &metodo, &jack)
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("statistica", statistica)?;
    scrivi_bootstrap(py, &out, &stime, originale, &iv, &metodo, alpha)?;
    out.set_item("n1", n1)?;
    out.set_item("n2", n2)?;
    out.set_item("seed", seed)?;
    out.set_item("n_thread", thread)?;
    Ok(out)
}

// ---------------------------------------------------------------- bootstrap, correlazione

/// Pearson dai dati centrati (vettori della stessa lunghezza), NaN se una varianza e' nulla.
fn pearson_centrata(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        let (da, db) = (a - mx, b - my);
        sxx += da * da;
        syy += db * db;
        sxy += da * db;
    }
    if sxx <= 0.0 || syy <= 0.0 {
        f64::NAN
    } else {
        sxy / (sxx * syy).sqrt()
    }
}

fn correlazione_campione(x: &[f64], y: &[f64], spearman: bool) -> f64 {
    if spearman {
        pearson_centrata(&ranghi_medi(x), &ranghi_medi(y))
    } else {
        pearson_centrata(x, y)
    }
}

/// Bootstrap delle coppie per la correlazione (Pearson o Spearman) con intervalli percentile, basic o BCa.
/// Le repliche con varianza nulla (correlazione indefinita) vengono scartate e contate in `n_scartate`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(x, y, n_reps=10000, alpha=0.05, seed=123456789, metodo="bca", n_thread=None, tipo="pearson"))]
pub fn bootstrap_correlazione<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    n_reps: usize,
    alpha: f64,
    seed: u64,
    metodo: &str,
    n_thread: Option<usize>,
    tipo: &str,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&x, "x")?;
    finite(&y, "y")?;
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length."));
    }
    let n = x.len();
    if n < 4 {
        return Err(PyValueError::new_err("At least 4 pairs are required."));
    }
    let metodo = controlla_bootstrap(n_reps, alpha, metodo)?;
    let spearman = match tipo.to_lowercase().as_str() {
        "pearson" => false,
        "spearman" => true,
        _ => return Err(PyValueError::new_err("tipo: pearson or spearman.")),
    };
    let bca = metodo == "bca";
    if n.checked_mul(n_reps).is_none_or(|l| l > MAX_LAVORO) {
        return Err(PyValueError::new_err(
            "Bootstrap exceeds 1000000000 sampled values; reduce data size or n_reps.",
        ));
    }
    if bca && spearman && n > 3000 {
        return Err(PyValueError::new_err(
            "BCa for Spearman supports at most 3000 pairs; use metodo='percentile'.",
        ));
    }
    let originale = correlazione_campione(&x, &y, spearman);
    if !originale.is_finite() {
        return Err(PyValueError::new_err("x and y must not be constant."));
    }
    let thread = scegli_thread(n_thread, n * n_reps)?;
    let (mut stime, jack) = py.detach(|| {
        let mut s = vec![0.0; n_reps];
        riempi_parallelo(&mut s, thread, |r, buf| {
            let mut rng = rng_replica(seed, r);
            buf.clear();
            for _ in 0..n {
                let k = rng.index(n);
                buf.push(x[k]);
                buf.push(y[k]);
            }
            let xs: Vec<f64> = buf.iter().step_by(2).copied().collect();
            let ys: Vec<f64> = buf.iter().skip(1).step_by(2).copied().collect();
            correlazione_campione(&xs, &ys, spearman)
        });
        let j: Vec<f64> = if bca {
            (0..n)
                .map(|i| {
                    let xs: Vec<f64> = x
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != i)
                        .map(|(_, v)| *v)
                        .collect();
                    let ys: Vec<f64> = y
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != i)
                        .map(|(_, v)| *v)
                        .collect();
                    correlazione_campione(&xs, &ys, spearman)
                })
                .collect()
        } else {
            Vec::new()
        };
        (s, j)
    });
    py.check_signals()?;
    let totali = stime.len();
    stime.retain(|v| v.is_finite());
    let scartate = totali - stime.len();
    if (stime.len() as f64) < 0.9 * totali as f64 {
        return Err(PyValueError::new_err(
            "More than 10% of the resamples have an undefined correlation; the sample is too small or too discrete.",
        ));
    }
    if jack.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "Leave-one-out correlations are undefined for these data.",
        ));
    }
    let iv = calcola_intervallo(&mut stime, originale, alpha, &metodo, &jack)
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("statistica", if spearman { "spearman" } else { "pearson" })?;
    scrivi_bootstrap(py, &out, &stime, originale, &iv, &metodo, alpha)?;
    out.set_item("n", n)?;
    out.set_item("n_scartate", scartate)?;
    out.set_item("seed", seed)?;
    out.set_item("n_thread", thread)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combinazioni_e_prossima() {
        assert_eq!(combinazioni(10, 3), 120.0);
        let mut idx = vec![0, 1];
        let mut n = 1;
        while prossima(&mut idx, 5) {
            n += 1;
        }
        assert_eq!(n, 10);
    }

    #[test]
    fn permutazione_esatta_due_campioni() {
        // [1,2] contro [3,4]: 6 partizioni, differenza osservata -2 (la piu' estrema insieme a +2): p = 2/6
        let pooled = [1.0, 2.0, 3.0, 4.0];
        let (c, t) = permutazione_due_core(
            &pooled,
            2,
            StatDue::DiffMedie,
            Alt::Due,
            -2.0,
            1e-12,
            true,
            0,
            1,
            1,
        );
        assert_eq!((c, t), (2, 6));
    }

    #[test]
    fn monte_carlo_indipendente_dai_thread() {
        let pooled = [1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0, 7.0];
        let a = permutazione_due_core(
            &pooled,
            4,
            StatDue::DiffMediane,
            Alt::Due,
            1.5,
            1e-12,
            false,
            500,
            7,
            1,
        );
        let b = permutazione_due_core(
            &pooled,
            4,
            StatDue::DiffMediane,
            Alt::Due,
            1.5,
            1e-12,
            false,
            500,
            7,
            4,
        );
        assert_eq!(a, b);
    }

    #[test]
    fn jackknife_medie_formula_chiusa() {
        let g1 = [1.0, 4.0, 2.0, 8.0];
        let g2 = [3.0, 5.0, 9.0];
        let veloce = jackknife_due(&g1, &g2, StatDue::DiffMedie, 1);
        let lento: Vec<f64> = (0..g1.len())
            .map(|i| {
                let a: Vec<f64> = g1
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i)
                    .map(|(_, v)| *v)
                    .collect();
                mean(&a) - mean(&g2)
            })
            .collect();
        for (a, b) in veloce.iter().zip(&lento) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
