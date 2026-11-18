// src/matrix.rs
// Operazioni di algebra lineare di base (determinante, inversa, moltiplicazione, traccia)
// in puro Rust ad alte prestazioni, ottimizzate per matrici p x p di piccole e medie dimensioni.

#[derive(Debug, Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_2d(grid: &[Vec<f64>]) -> Self {
        let rows = grid.len();
        let cols = if rows > 0 { grid[0].len() } else { 0 };
        let mut data = Vec::with_capacity(rows * cols);
        for row in grid {
            data.extend_from_slice(row);
        }
        Self { rows, cols, data }
    }

    #[inline(always)]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline(always)]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    pub fn transpose(&self) -> Self {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c));
            }
        }
        out
    }

    pub fn matmul(&self, other: &Matrix) -> Result<Matrix, &'static str> {
        if self.cols != other.rows {
            return Err("Dimensioni incompatibili per il prodotto matriciale.");
        }
        let mut out = Matrix::zeros(self.rows, other.cols);
        for r in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(r, k);
                for c in 0..other.cols {
                    let b = other.get(k, c);
                    let cur = out.get(r, c);
                    out.set(r, c, cur + a * b);
                }
            }
        }
        Ok(out)
    }

    pub fn add(&self, other: &Matrix) -> Result<Matrix, &'static str> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err("Dimensioni incompatibili per la somma matriciale.");
        }
        let mut out = Matrix::zeros(self.rows, self.cols);
        for i in 0..self.data.len() {
            out.data[i] = self.data[i] + other.data[i];
        }
        Ok(out)
    }

    pub fn sub(&self, other: &Matrix) -> Result<Matrix, &'static str> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err("Dimensioni incompatibili per la sottrazione matriciale.");
        }
        let mut out = Matrix::zeros(self.rows, self.cols);
        for i in 0..self.data.len() {
            out.data[i] = self.data[i] - other.data[i];
        }
        Ok(out)
    }

    pub fn trace(&self) -> Result<f64, &'static str> {
        if self.rows != self.cols {
            return Err("La traccia richiede una matrice quadrata.");
        }
        let mut tr = 0.0;
        for i in 0..self.rows {
            tr += self.get(i, i);
        }
        Ok(tr)
    }

    /// Calcolo del determinante tramite fattorizzazione LU con pivoting parziale
    pub fn det(&self) -> Result<f64, &'static str> {
        if self.rows != self.cols {
            return Err("Il determinante richiede una matrice quadrata.");
        }
        let n = self.rows;
        let mut a = self.clone();
        let mut det = 1.0;

        for i in 0..n {
            // Ricerca del pivot massimo
            let mut max_row = i;
            let mut max_val = a.get(i, i).abs();
            for r in (i + 1)..n {
                let v = a.get(r, i).abs();
                if v > max_val {
                    max_val = v;
                    max_row = r;
                }
            }

            if max_val < 1e-15 {
                return Ok(0.0);
            }

            if max_row != i {
                // Scambio righe
                for c in 0..n {
                    let tmp = a.get(i, c);
                    a.set(i, c, a.get(max_row, c));
                    a.set(max_row, c, tmp);
                }
                det = -det;
            }

            let pivot = a.get(i, i);
            det *= pivot;

            for r in (i + 1)..n {
                let factor = a.get(r, i) / pivot;
                for c in (i + 1)..n {
                    let v = a.get(r, c) - factor * a.get(i, c);
                    a.set(r, c, v);
                }
            }
        }

        Ok(det)
    }

    /// Inversa della matrice tramite eliminazione di Gauss-Jordan con pivoting parziale
    pub fn inv(&self) -> Result<Matrix, &'static str> {
        if self.rows != self.cols {
            return Err("L'inversione richiede una matrice quadrata.");
        }
        let n = self.rows;
        let mut a = self.clone();
        let mut inv = Matrix::zeros(n, n);
        for i in 0..n {
            inv.set(i, i, 1.0);
        }

        for i in 0..n {
            // Ricerca pivot
            let mut pivot_row = i;
            let mut max_val = a.get(i, i).abs();
            for r in (i + 1)..n {
                let v = a.get(r, i).abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = r;
                }
            }

            if max_val < 1e-15 {
                return Err("Matrice singolare: inversione non possibile.");
            }

            if pivot_row != i {
                for c in 0..n {
                    let tmp_a = a.get(i, c);
                    a.set(i, c, a.get(pivot_row, c));
                    a.set(pivot_row, c, tmp_a);

                    let tmp_inv = inv.get(i, c);
                    inv.set(i, c, inv.get(pivot_row, c));
                    inv.set(pivot_row, c, tmp_inv);
                }
            }

            let pivot = a.get(i, i);
            let inv_pivot = 1.0 / pivot;

            for c in 0..n {
                a.set(i, c, a.get(i, c) * inv_pivot);
                inv.set(i, c, inv.get(i, c) * inv_pivot);
            }

            for r in 0..n {
                if r != i {
                    let factor = a.get(r, i);
                    for c in 0..n {
                        let va = a.get(r, c) - factor * a.get(i, c);
                        a.set(r, c, va);
                        let vi = inv.get(r, c) - factor * inv.get(i, c);
                        inv.set(r, c, vi);
                    }
                }
            }
        }

        Ok(inv)
    }
}
