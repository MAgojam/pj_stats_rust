// Bootstrap avanzato: intervalli percentile, basic e BCa con calcolo parallelo (thread standard).
// Ogni replica usa un generatore derivato da (seed, indice di replica): il risultato non dipende
// dal numero di thread. Nessuna dipendenza esterna. Il bootstrap storico (bootstrap.rs) resta invariato.
use crate::{
    bootstrap::SplitMix64,
    descriptives::calcola_quantili_ordinati,
    distributions::{normal_cdf, normal_quantile},
    validation::{compensated_sum, finite, mean},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

const MAX_LAVORO: usize = 1_000_000_000;
// Il jackknife per BCa costa O(n^2) per le statistiche senza formula chiusa.
const MAX_N_BCA: usize = 20_000;
const MAX_THREAD: usize = 64;

#[derive(Clone, Copy, PartialEq)]
enum Stat {
    Media,
    Mediana,
    DevStd,
    Varianza,
}

impl Stat {
    fn parse(nome: &str) -> Option<Self> {
        match nome {
            "media" => Some(Self::Media),
            "mediana" => Some(Self::Mediana),
            "dev_std" => Some(Self::DevStd),
            "varianza" => Some(Self::Varianza),
            _ => None,
        }
    }

    /// Valuta la statistica. Il campione puo' essere riordinato (serve alla mediana).
    fn eval(self, campione: &mut [f64]) -> f64 {
        match self {
            Self::Media => mean(campione),
            Self::Mediana => {
                let n = campione.len();
                let (sotto, centro, _) = campione.select_nth_unstable_by(n / 2, f64::total_cmp);
                if n % 2 == 1 {
                    *centro
                } else {
                    let inferiore = sotto.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    inferiore * 0.5 + *centro * 0.5
                }
            }
            Self::DevStd | Self::Varianza => {
                let m = mean(campione);
                let somma = compensated_sum(campione.iter().map(|x| (x - m) * (x - m)));
                let varianza = somma / (campione.len() - 1) as f64;
                if self == Self::DevStd {
                    varianza.sqrt()
                } else {
                    varianza
                }
            }
        }
    }
}

/// Riempie `out` chiamando f(indice_globale, buffer); ogni valore dipende solo dall'indice globale,
/// quindi il risultato e' identico per qualunque numero di thread.
pub(crate) fn riempi_parallelo<F>(out: &mut [f64], thread: usize, f: F)
where
    F: Fn(usize, &mut Vec<f64>) -> f64 + Sync,
{
    if thread <= 1 || out.len() < 2 {
        let mut buffer = Vec::new();
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = f(i, &mut buffer);
        }
        return;
    }
    let blocco = out.len().div_ceil(thread);
    std::thread::scope(|scope| {
        for (b, parte) in out.chunks_mut(blocco).enumerate() {
            let f = &f;
            scope.spawn(move || {
                let mut buffer = Vec::new();
                for (j, slot) in parte.iter_mut().enumerate() {
                    *slot = f(b * blocco + j, &mut buffer);
                }
            });
        }
    });
}

fn stime_bootstrap(dati: &[f64], stat: Stat, n_reps: usize, seed: u64, thread: usize) -> Vec<f64> {
    let n = dati.len();
    let mut stime = vec![0.0; n_reps];
    riempi_parallelo(&mut stime, thread, |r, campione| {
        let base = seed.wrapping_add((r as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
        let mut rng = SplitMix64::new(SplitMix64::new(base).next_u64());
        campione.clear();
        campione.extend((0..n).map(|_| dati[rng.index(n)]));
        stat.eval(campione)
    });
    stime
}

/// Stime leave-one-out. Per la media vale la formula chiusa (O(n)).
fn jackknife(dati: &[f64], stat: Stat, thread: usize) -> Vec<f64> {
    let n = dati.len();
    if stat == Stat::Media {
        let m = mean(dati);
        return dati.iter().map(|x| m + (m - x) / (n - 1) as f64).collect();
    }
    let mut stime = vec![0.0; n];
    riempi_parallelo(&mut stime, thread, |i, campione| {
        campione.clear();
        campione.extend_from_slice(&dati[..i]);
        campione.extend_from_slice(&dati[i + 1..]);
        stat.eval(campione)
    });
    stime
}

pub(crate) fn scegli_thread(richiesti: Option<usize>, lavoro: usize) -> PyResult<usize> {
    match richiesti {
        Some(t) if (1..=MAX_THREAD).contains(&t) => Ok(t),
        Some(_) => Err(PyValueError::new_err(format!(
            "n_thread must be between 1 and {MAX_THREAD}."
        ))),
        None if lavoro < 2_000_000 => Ok(1),
        None => Ok(std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8)),
    }
}

/// Livello corretto BCa per il quantile normale `z`.
fn livello_bca(z0: f64, a: f64, z: f64) -> PyResult<f64> {
    let u = z0 + z;
    let denominatore = 1.0 - a * u;
    if !denominatore.is_finite() || denominatore <= 0.0 {
        return Err(PyValueError::new_err(
            "BCa adjustment is undefined for these data; use metodo='percentile'.",
        ));
    }
    Ok(normal_cdf(z0 + u / denominatore).clamp(0.0, 1.0))
}

/// Bootstrap con intervalli percentile, basic o BCa; repliche parallele e riproducibili.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(dati, statistica="media", n_reps=10000, alpha=0.05, seed=123456789, metodo="bca", n_thread=None))]
pub fn bootstrap_ci<'py>(
    py: Python<'py>,
    dati: Vec<f64>,
    statistica: &str,
    n_reps: usize,
    alpha: f64,
    seed: u64,
    metodo: &str,
    n_thread: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    finite(&dati, "dati")?;
    let n = dati.len();
    if n < 3 {
        return Err(PyValueError::new_err(
            "Bootstrap requires at least three finite observations.",
        ));
    }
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
    let stat = Stat::parse(statistica)
        .ok_or_else(|| PyValueError::new_err("statistica: media, mediana, dev_std or varianza."))?;
    let metodo = metodo.to_lowercase();
    if !["percentile", "basic", "bca"].contains(&metodo.as_str()) {
        return Err(PyValueError::new_err("metodo: percentile, basic or bca."));
    }
    let bca = metodo == "bca";
    if n.checked_mul(n_reps)
        .is_none_or(|lavoro| lavoro > MAX_LAVORO)
    {
        return Err(PyValueError::new_err(
            "Bootstrap exceeds 1000000000 sampled values; reduce data size or n_reps.",
        ));
    }
    if bca && stat != Stat::Media && n > MAX_N_BCA {
        return Err(PyValueError::new_err(format!(
            "BCa for this statistic supports at most {MAX_N_BCA} observations; use metodo='percentile'."
        )));
    }
    let thread = scegli_thread(n_thread, n * n_reps)?;
    let originale = stat.eval(&mut dati.clone());
    let (mut stime, jack) = py.detach(|| {
        let stime = stime_bootstrap(&dati, stat, n_reps, seed, thread);
        let jack = if bca {
            jackknife(&dati, stat, thread)
        } else {
            Vec::new()
        };
        (stime, jack)
    });
    py.check_signals()?;
    if !originale.is_finite() || stime.iter().chain(jack.iter()).any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "Bootstrap estimates exceed finite range.",
        ));
    }
    let centro = mean(&stime);
    let varianza =
        compensated_sum(stime.iter().map(|v| (v - centro) * (v - centro))) / (n_reps - 1) as f64;
    let se = varianza.sqrt();
    if !centro.is_finite() || !se.is_finite() {
        return Err(PyValueError::new_err(
            "Bootstrap moments exceed finite range.",
        ));
    }
    // z0 usa la correzione a meta' per i valori uguali all'originale (statistiche discrete, es. mediana).
    let sotto = stime.iter().filter(|v| **v < originale).count();
    let uguali = stime.iter().filter(|v| **v == originale).count();
    stime.sort_by(f64::total_cmp);
    let dict = PyDict::new(py);
    let (inferiore, superiore) = match metodo.as_str() {
        "percentile" => {
            let q = calcola_quantili_ordinati(&stime, &[alpha / 2.0, 1.0 - alpha / 2.0]);
            (q[0], q[1])
        }
        "basic" => {
            let q = calcola_quantili_ordinati(&stime, &[alpha / 2.0, 1.0 - alpha / 2.0]);
            (2.0 * originale - q[1], 2.0 * originale - q[0])
        }
        _ => {
            let proporzione = (sotto as f64 + 0.5 * uguali as f64) / n_reps as f64;
            if proporzione <= 0.0 || proporzione >= 1.0 {
                return Err(PyValueError::new_err(
                    "BCa is undefined: the original estimate lies outside the bootstrap distribution; use metodo='percentile'.",
                ));
            }
            let z0 = normal_quantile(proporzione);
            let media_jack = mean(&jack);
            let numeratore = compensated_sum(jack.iter().map(|v| (media_jack - v).powi(3)));
            let denominatore = compensated_sum(jack.iter().map(|v| (media_jack - v).powi(2)));
            let a = if denominatore > 0.0 {
                numeratore / (6.0 * denominatore.powf(1.5))
            } else {
                0.0
            };
            if !z0.is_finite() || !a.is_finite() {
                return Err(PyValueError::new_err(
                    "BCa constants are not finite; use metodo='percentile'.",
                ));
            }
            let p_inf = livello_bca(z0, a, normal_quantile(alpha / 2.0))?;
            let p_sup = livello_bca(z0, a, normal_quantile(1.0 - alpha / 2.0))?;
            let q = calcola_quantili_ordinati(&stime, &[p_inf, p_sup]);
            dict.set_item("z0", z0)?;
            dict.set_item("accelerazione", a)?;
            dict.set_item("alpha_inferiore", p_inf)?;
            dict.set_item("alpha_superiore", p_sup)?;
            (q[0], q[1])
        }
    };
    dict.set_item("statistica", statistica)?;
    dict.set_item("metodo", metodo.as_str())?;
    dict.set_item("n", n)?;
    dict.set_item("stima_originale", originale)?;
    dict.set_item("stima_bootstrap", centro)?;
    dict.set_item("bias", centro - originale)?;
    dict.set_item("se_bootstrap", se)?;
    dict.set_item("ci_lower", inferiore)?;
    dict.set_item("ci_upper", superiore)?;
    dict.set_item("alpha", alpha)?;
    dict.set_item("n_ricampionamenti", n_reps)?;
    dict.set_item("seed", seed)?;
    dict.set_item("n_thread", thread)?;
    Ok(dict)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dati_prova() -> Vec<f64> {
        (0..40)
            .map(|i| ((i * 37 % 23) as f64).sin() * 5.0 + i as f64 * 0.1)
            .collect()
    }

    #[test]
    fn risultato_indipendente_dal_numero_di_thread() {
        let dati = dati_prova();
        for stat in [Stat::Media, Stat::Mediana, Stat::DevStd, Stat::Varianza] {
            let uno = stime_bootstrap(&dati, stat, 257, 42, 1);
            for thread in [2, 3, 8] {
                assert_eq!(uno, stime_bootstrap(&dati, stat, 257, 42, thread));
            }
        }
    }

    #[test]
    fn mediana_come_riferimento_ordinato() {
        for lunghezza in [3usize, 4, 7, 10] {
            let dati: Vec<f64> = dati_prova().into_iter().take(lunghezza).collect();
            let mut ordinati = dati.clone();
            ordinati.sort_by(f64::total_cmp);
            let atteso = if lunghezza % 2 == 1 {
                ordinati[lunghezza / 2]
            } else {
                (ordinati[lunghezza / 2 - 1] + ordinati[lunghezza / 2]) / 2.0
            };
            assert!((Stat::Mediana.eval(&mut dati.clone()) - atteso).abs() < 1e-12);
        }
    }

    #[test]
    fn jackknife_media_formula_chiusa() {
        let dati = dati_prova();
        let veloce = jackknife(&dati, Stat::Media, 1);
        for (i, valore) in veloce.iter().enumerate() {
            let mut resto: Vec<f64> = dati.clone();
            resto.remove(i);
            assert!((valore - mean(&resto)).abs() < 1e-10);
        }
    }

    #[test]
    fn jackknife_parallelo_uguale_al_seriale() {
        let dati = dati_prova();
        assert_eq!(
            jackknife(&dati, Stat::Mediana, 1),
            jackknife(&dati, Stat::Mediana, 4)
        );
    }
}
