// Reproducible, non-cryptographic statistical resampling. No Python dependencies.
use crate::{
    descriptives::calcola_quantili_f64,
    validation::{finite, mean},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

pub struct SplitMix64 {
    state: u64,
}
impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn index(&mut self, n: usize) -> usize {
        // Rejection avoids the modulo bias of next_u64() % n.
        let bound = n as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound) as usize;
            }
        }
    }
}

pub fn bootstrap_impl<'py>(
    py: Python<'py>,
    dati: &[f64],
    n_reps: usize,
    alpha: f64,
    seed: u64,
    statistic: &str,
) -> PyResult<Bound<'py, PyDict>> {
    finite(dati, "dati")?;
    if dati.len() < 3 {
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
    if statistic != "media" && statistic != "mediana" {
        return Err(PyValueError::new_err(
            "statistica must be media or mediana.",
        ));
    }
    if dati
        .len()
        .checked_mul(n_reps)
        .is_none_or(|work| work > 1_000_000_000)
    {
        return Err(PyValueError::new_err(
            "Bootstrap exceeds 1000000000 sampled values; reduce data size or n_reps.",
        ));
    }
    let calc = |sample: &[f64]| {
        if statistic == "media" {
            mean(sample)
        } else {
            calcola_quantili_f64(sample.to_vec(), &[0.5])[0]
        }
    };
    let original = calc(dati);
    let mut rng = SplitMix64::new(seed);
    let (mut estimates, center, sd) = py.detach(|| {
        let mut estimates = Vec::with_capacity(n_reps);
        let mut sample = vec![0.0; dati.len()];
        for _ in 0..n_reps {
            for value in &mut sample {
                *value = dati[rng.index(dati.len())];
            }
            estimates.push(calc(&sample));
        }
        let center = mean(&estimates);
        let variance =
            estimates.iter().map(|v| (v - center).powi(2)).sum::<f64>() / (n_reps - 1) as f64;
        (estimates, center, variance.sqrt())
    });
    py.check_signals()?;
    if !center.is_finite() || !sd.is_finite() {
        return Err(PyValueError::new_err(
            "Bootstrap moments exceed finite range.",
        ));
    }
    estimates.sort_by(f64::total_cmp);
    let ci = crate::descriptives::calcola_quantili_ordinati(
        &estimates,
        &[alpha / 2.0, 1.0 - alpha / 2.0],
    );
    let dict = PyDict::new(py);
    dict.set_item("statistica", statistic)?;
    dict.set_item("stima_originale", original)?;
    dict.set_item("stima_bootstrap", center)?;
    // Preserve all keys used by bootstrap_media / example71.
    if statistic == "media" {
        dict.set_item("media_originale", original)?;
        dict.set_item("media_bootstrap", center)?;
    }
    dict.set_item("bias", center - original)?;
    dict.set_item("se_bootstrap", sd)?;
    dict.set_item("n_ricampionamenti", n_reps)?;
    dict.set_item("alpha", alpha)?;
    dict.set_item("seed", seed)?;
    dict.set_item("ci_lower", ci[0])?;
    dict.set_item("ci_upper", ci[1])?;
    Ok(dict)
}
