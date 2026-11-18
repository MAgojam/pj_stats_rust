use pyo3::{PyResult, exceptions::PyValueError};

pub fn finite(values: &[f64], name: &str) -> PyResult<()> {
    if values.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name}: values must be finite; remove missing observations explicitly."
        )));
    }
    Ok(())
}

/// Shift before summation to preserve small deviations around a large offset.
pub fn mean(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let anchor = values[0];
    let shifted = compensated_sum(values.iter().map(|x| (x - anchor) / n));
    if shifted.is_finite() {
        anchor + shifted
    } else {
        compensated_sum(values.iter().map(|x| x / n))
    }
}

pub fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum: f64 = 0.0;
    let mut correction = 0.0;
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}
