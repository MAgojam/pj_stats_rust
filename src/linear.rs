//! Rank-checked projection algebra. Owned Rust data, no BLAS/Python dependency.
use crate::matrix::Matrix;

fn dot(x: &[f64], y: &[f64]) -> f64 {
    crate::validation::compensated_sum(x.iter().zip(y).map(|(a, b)| a * b))
}

fn remove_basis(v: &mut [f64], basis: &[Vec<f64>]) {
    // Reorthogonalization prevents the loss of orthogonality of one-pass MGS.
    for _ in 0..2 {
        for q in basis {
            let score = dot(v, q);
            for (value, qi) in v.iter_mut().zip(q) {
                *value -= score * qi;
            }
        }
    }
}

pub fn orthonormal(columns: &[Vec<f64>], against: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let mut basis = Vec::with_capacity(columns.len());
    for column in columns {
        let scale = dot(column, column).sqrt();
        if !scale.is_finite() || scale == 0.0 {
            return Err("The between-subject design has a zero or overflowing column.".into());
        }
        let mut v: Vec<f64> = column.iter().map(|x| x / scale).collect();
        remove_basis(&mut v, against);
        remove_basis(&mut v, &basis);
        let length = dot(&v, &v).sqrt();
        if !length.is_finite() || length < 1e-10 {
            return Err(
                "The between-subject design is rank deficient or numerically collinear.".into(),
            );
        }
        for value in &mut v {
            *value /= length;
        }
        basis.push(v);
    }
    Ok(basis)
}

pub fn residual_sscp(y: &Matrix, q: &[Vec<f64>]) -> Result<Matrix, String> {
    let mut residual = y.clone();
    for c in 0..y.cols {
        let mut column: Vec<f64> = (0..y.rows).map(|r| y.get(r, c)).collect();
        remove_basis(&mut column, q);
        for (r, value) in column.into_iter().enumerate() {
            residual.set(r, c, value);
        }
    }
    let mut e = Matrix::zeros(y.cols, y.cols);
    for r in 0..y.cols {
        for c in 0..=r {
            let value = crate::validation::compensated_sum(
                (0..y.rows).map(|i| residual.get(i, r) * residual.get(i, c)),
            );
            if !value.is_finite() {
                return Err("Residual cross-products exceed finite range.".into());
            }
            e.set(r, c, value);
            e.set(c, r, value);
        }
    }
    Ok(e)
}

/// A partial hypothesis is the projection onto the removed term, orthogonal
/// to every other design column. This avoids subtracting two nearly equal SSEs.
pub fn hypothesis_sscp(
    y: &Matrix,
    design: &[Vec<f64>],
    removed: &[usize],
) -> Result<Matrix, String> {
    let retained: Vec<Vec<f64>> = design
        .iter()
        .enumerate()
        .filter(|(i, _)| !removed.contains(i))
        .map(|(_, v)| v.clone())
        .collect();
    let reduced = orthonormal(&retained, &[])?;
    let term: Vec<Vec<f64>> = removed.iter().map(|i| design[*i].clone()).collect();
    let hypothesis = orthonormal(&term, &reduced)?;
    let mut h = Matrix::zeros(y.cols, y.cols);
    for q in hypothesis {
        let scores: Vec<f64> = (0..y.cols)
            .map(|c| crate::validation::compensated_sum((0..y.rows).map(|i| q[i] * y.get(i, c))))
            .collect();
        for r in 0..y.cols {
            for c in 0..y.cols {
                let value = h.get(r, c) + scores[r] * scores[c];
                if !value.is_finite() {
                    return Err("Hypothesis cross-products exceed finite range.".into());
                }
                h.set(r, c, value);
            }
        }
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_and_projection() {
        let x = vec![vec![1.; 4], vec![1., 2., 3., 4.]];
        let q = orthonormal(&x, &[]).unwrap();
        assert!(dot(&q[0], &q[1]).abs() < 1e-14);
        assert!(orthonormal(&[x[0].clone(), x[0].clone()], &[]).is_err());
        let y = Matrix::from_2d(&[vec![1.], vec![3.], vec![2.], vec![5.]]);
        let e = residual_sscp(&y, &q).unwrap();
        let h = hypothesis_sscp(&y, &x, &[1]).unwrap();
        assert!((e.get(0, 0) - 2.7).abs() < 1e-12);
        assert!((h.get(0, 0) - 6.05).abs() < 1e-12);
    }
}
