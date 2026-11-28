// src/distributions.rs
// Implementazione zero-dipendenze ad alta precisione delle distribuzioni statistiche
// (Normale, Student-t, Chi-Quadro, Fisher F) tramite funzioni gamma e beta incomplete.

use std::f64::consts::PI;

/// Approssimazione di Lanczos per ln(Gamma(z)) con precisione < 1e-14
pub fn ln_gamma(z: f64) -> f64 {
    // Exact constants avoid cancellation of the Lanczos sum at these common
    // shapes (normal/erf use a=.5). Do not round general numerical results.
    if z == 0.5 {
        return 0.5 * PI.ln();
    }
    if z == 1.0 || z == 2.0 {
        return 0.0;
    }
    if z < 0.5 {
        // Formula di riflessione: Gamma(1-z) * Gamma(z) = pi / sin(pi * z)
        return PI.ln() - (PI * z).sin().abs().ln() - ln_gamma(1.0 - z);
    }

    let coef = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109585720526,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];

    let x = z - 1.0;
    let mut sum = coef[0];
    for (i, &c) in coef[1..].iter().enumerate() {
        sum += c / (x + (i + 1) as f64);
    }

    let t = x + 7.5;
    (2.0 * PI).sqrt().ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// Funzione Beta incompleta regolarizzata I_x(a, b) tramite frazione continua di Lentz
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if !a.is_finite()
        || !b.is_finite()
        || a <= 0.0
        || b <= 0.0
        || x.is_nan()
        || !(0.0..=1.0).contains(&x)
    {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - betainc(b, a, 1.0 - x);
    }
    let front =
        (a * x.ln() + b * (-x).ln_1p() - ln_gamma(a) - ln_gamma(b) + ln_gamma(a + b)).exp() / a;
    let tiny = 1e-300;
    let protect = |v: f64| if v.abs() < tiny { tiny.copysign(v) } else { v };
    let mut c = 1.0;
    let mut d = 1.0 / protect(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..=10000 {
        let mf = m as f64;
        // Even term must precede odd term in the continued fraction.
        let even = mf * (b - mf) * x / ((a + 2.0 * mf - 1.0) * (a + 2.0 * mf));
        d = 1.0 / protect(1.0 + even * d);
        c = protect(1.0 + even / c);
        h *= d * c;
        let odd = -(a + mf) * (a + b + mf) * x / ((a + 2.0 * mf) * (a + 2.0 * mf + 1.0));
        d = 1.0 / protect(1.0 + odd * d);
        c = protect(1.0 + odd / c);
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= 4.0 * f64::EPSILON {
            return (front * h).clamp(0.0, 1.0);
        }
    }
    f64::NAN // Never silently return an unconverged probability.
}

/// CDF della distribuzione di Student t con df gradi di libertà
pub fn student_t_cdf(t: f64, df: f64) -> f64 {
    if !df.is_finite() || df <= 0.0 || t.is_nan() {
        return f64::NAN;
    }
    let x = df / (df + t * t);
    let p_half = 0.5 * betainc(0.5 * df, 0.5, x);
    if t >= 0.0 { 1.0 - p_half } else { p_half }
}

/// p-value bilaterale (two-tailed) per la statistica t di Student
pub fn student_t_two_tailed_p(t: f64, df: f64) -> f64 {
    if !df.is_finite() || df <= 0.0 || t.is_nan() {
        return f64::NAN;
    }
    let x = df / (df + t * t);
    betainc(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

/// erf(x) esatta fino a ~1e-14: erf(|x|) = P(1/2, x^2) (gamma incompleta regolarizzata).
/// Sostituisce la vecchia approssimazione di Abramowitz-Stegun (errore ~1e-7).
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let valore = gammp(0.5, x * x);
    if x >= 0.0 { valore } else { -valore }
}

/// CDF della distribuzione Normale Standard N(0, 1)
pub fn normal_cdf(z: f64) -> f64 {
    let tail = 0.5 * chi_squared_p_value(z * z, 1.0);
    if z >= 0.0 { 1.0 - tail } else { tail }
}

/// p-value bilaterale per la distribuzione Normale Standard Z
pub fn normal_two_tailed_p(z: f64) -> f64 {
    chi_squared_p_value(z * z, 1.0)
}

/// Quantile della Normale Standard: stima di Acklam raffinata con un passo di Halley sulla
/// coda inferiore (min(p, 1-p) è esatto, quindi il risultato è accurato anche per p vicino a 1).
/// Precisione dell'ordine di 1e-15 (la sola stima di Acklam arrivava a ~1e-9).
pub fn normal_quantile(p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    let coda = p.min(1.0 - p);
    let mut x = acklam_quantile(coda);
    let densita = (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
    if densita > 0.0 && densita.is_finite() {
        let u = (normal_cdf(x) - coda) / densita;
        let corretto = x - u / (1.0 + 0.5 * x * u);
        if corretto.is_finite() {
            x = corretto;
        }
    }
    if p < 0.5 { x } else { -x }
}

/// Stima iniziale razionale di Acklam (errore relativo < 1.2e-9), usata da normal_quantile.
fn acklam_quantile(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if (p - 0.5).abs() < 1e-15 {
        return 0.0;
    }

    let a = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    let b = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    let c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    let d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    }
}

/// Quantile t by inversion of the survival probability, including small df.
pub fn student_t_quantile(p: f64, df: f64) -> f64 {
    if !df.is_finite() || df <= 0.0 || p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    let tail = p.min(1.0 - p);
    let mut lo = 0.0;
    let mut hi = 1.0;
    while 0.5 * student_t_two_tailed_p(hi, df) > tail {
        hi *= 2.0;
        if !hi.is_finite() {
            return if p < 0.5 { -hi } else { hi };
        }
    }
    for _ in 0..200 {
        let mid = lo + (hi - lo) * 0.5;
        if mid == lo || mid == hi {
            break;
        }
        if 0.5 * student_t_two_tailed_p(mid, df) > tail {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let q = lo + (hi - lo) * 0.5;
    if p < 0.5 { -q } else { q }
}

/// p-value per la statistica F di Fisher con df1 e df2 gradi di libertà
pub fn fisher_f_p_value(f: f64, df1: f64, df2: f64) -> f64 {
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 || f.is_nan() || f < 0.0 {
        return f64::NAN;
    }
    if f == f64::INFINITY {
        return 0.0;
    }
    // Direct survival tail avoids subtracting a CDF close to one.
    betainc(0.5 * df2, 0.5 * df1, df2 / (df2 + df1 * f))
}

/// Funzione Gamma incompleta regolarizzata P(a, x)
pub fn gammp(a: f64, x: f64) -> f64 {
    if !a.is_finite() || a <= 0.0 || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x >= a + 1.0 {
        return 1.0 - chi_squared_p_value(2.0 * x, 2.0 * a);
    }
    let mut sum = 1.0 / a;
    let mut term = sum;
    for n in 1..=10000 {
        term *= x / (a + n as f64);
        sum += term;
        if term.abs() <= sum.abs() * 4.0 * f64::EPSILON {
            return ((a * x.ln() - x - ln_gamma(a)).exp() * sum).clamp(0.0, 1.0);
        }
    }
    f64::NAN
}

/// p-value (coda destra) per il test Chi-quadro con df gradi di libertà
pub fn chi_squared_p_value(chi2: f64, df: f64) -> f64 {
    if !df.is_finite() || df <= 0.0 || chi2.is_nan() || chi2 < 0.0 {
        return f64::NAN;
    }
    if chi2 == f64::INFINITY {
        return 0.0;
    }
    if chi2 == 0.0 {
        return 1.0;
    }
    let a = 0.5 * df;
    let x = 0.5 * chi2;
    if x < a + 1.0 {
        return (1.0 - gammp(a, x)).clamp(0.0, 1.0);
    }
    let tiny = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=10000 {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 4.0 * f64::EPSILON {
            return ((a * x.ln() - x - ln_gamma(a)).exp() * h).clamp(0.0, 1.0);
        }
    }
    f64::NAN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_normale_valori_noti() {
        let noti = [
            (0.975, 1.959963984540054),
            (0.995, 2.5758293035489004),
            (0.001, -3.090232306167813),
        ];
        for (p, atteso) in noti {
            assert!((normal_quantile(p) - atteso).abs() < 1e-11, "p = {p}");
        }
    }

    #[test]
    fn quantile_normale_inverso_della_cdf_e_simmetrico() {
        for k in 1..400 {
            let p = k as f64 / 400.0;
            let z = normal_quantile(p);
            assert!((normal_cdf(z) - p).abs() < 1e-14, "p = {p}");
            assert!(
                (normal_quantile(1.0 - p) + z).abs() < 1e-13,
                "simmetria p = {p}"
            );
        }
        for esponente in 2..=300 {
            let p = 10f64.powi(-esponente);
            let z = normal_quantile(p);
            let ricostruita = normal_cdf(z);
            assert!(((ricostruita - p) / p).abs() < 1e-11, "p = {p}");
        }
    }

    #[test]
    fn erf_esatta() {
        let noti = [
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
        ];
        for (x, atteso) in noti {
            assert!(
                (erf(x) - atteso).abs() < 1e-14,
                "x = {x}: actual={}, expected={atteso}",
                erf(x)
            );
            assert!((erf(-x) + atteso).abs() < 1e-14, "x = -{x}");
        }
        assert_eq!(erf(0.0), 0.0);
    }
}
