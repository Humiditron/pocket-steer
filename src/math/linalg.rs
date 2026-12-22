/*
######################################################
||                                                  ||
||  File:       linalg.rs                           ||
||  Abstract:   Jacobi eigen, SPD power, thin SVD.  ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Pure-Rust `f64` dense symmetric eigensolver, SPD matrix powers, orthonormal
//! subspace construction, and exact low-rank + ridge covariance factorization.

use anyhow::Result;
use anyhow::bail;

/// Exact linear projection pair between pre-projection Mimi speaker latents
/// `z_t in R^{latent_dim}` and ambient Flow LM prompt embeddings
/// `e_t = W_spk z_t in Col(W_spk) subset R^{emb_dim}`.
#[derive(Debug, Clone)]
pub struct SpeakerSubspace {
    emb_dim: usize,
    latent_dim: usize,
    w_spk: Vec<f64>,
    pinv: Vec<f64>,
}

impl SpeakerSubspace {
    /// Constructs a [`SpeakerSubspace`] from row-major `flow_lm.speaker_proj_weight`
    /// of shape `[emb_dim, latent_dim]` using exact `f64` Gram inversion.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are invalid, weights are non-finite, or
    /// `W_spk^T W_spk` is rank-deficient.
    pub fn from_weight(w_spk_f32: &[f32], emb_dim: usize, latent_dim: usize) -> Result<Self> {
        if latent_dim == 0 || emb_dim < latent_dim {
            bail!("Invalid SpeakerSubspace dimensions: emb_dim={emb_dim}, latent_dim={latent_dim}");
        }
        let expected = emb_dim
            .checked_mul(latent_dim)
            .ok_or_else(|| anyhow::anyhow!("SpeakerSubspace dimension overflow"))?;
        if w_spk_f32.len() != expected {
            bail!(
                "speaker_proj_weight length {} != expected {expected} ({emb_dim}x{latent_dim})",
                w_spk_f32.len()
            );
        }
        if !w_spk_f32.iter().all(|v| v.is_finite()) {
            bail!("speaker_proj_weight contains NaN or Inf values");
        }

        let w_spk: Vec<f64> = w_spk_f32.iter().map(|&v| f64::from(v)).collect();

        // Gram matrix G = W_spk^T W_spk [latent_dim, latent_dim].
        let mut gram = vec![0.0_f64; latent_dim * latent_dim];
        for r in 0..emb_dim {
            let row = &w_spk[r * latent_dim..(r + 1) * latent_dim];
            for i in 0..latent_dim {
                let wi = row[i];
                for j in i..latent_dim {
                    gram[i * latent_dim + j] += wi * row[j];
                }
            }
        }
        for i in 0..latent_dim {
            for j in (i + 1)..latent_dim {
                gram[j * latent_dim + i] = gram[i * latent_dim + j];
            }
        }

        let eig = jacobi_symmetric_eigen(&gram, latent_dim);
        let min_eval = eig.values.iter().copied().fold(f64::INFINITY, f64::min);
        if !min_eval.is_finite() || min_eval <= 1e-8 {
            bail!(
                "speaker_proj_weight Gram matrix is rank-deficient (min eigenvalue={min_eval:.3e})"
            );
        }

        let mut inv_vals = Vec::with_capacity(latent_dim);
        for &lam in &eig.values {
            inv_vals.push(1.0_f64 / lam);
        }
        let mut gram_inv = vec![0.0_f64; latent_dim * latent_dim];
        for i in 0..latent_dim {
            for j in i..latent_dim {
                let mut sum = 0.0_f64;
                for k in 0..latent_dim {
                    sum += eig.vectors[i * latent_dim + k]
                        * inv_vals[k]
                        * eig.vectors[j * latent_dim + k];
                }
                gram_inv[i * latent_dim + j] = sum;
                gram_inv[j * latent_dim + i] = sum;
            }
        }

        // Exact Moore-Penrose pseudoinverse W_spk^+ = G^{-1} W_spk^T [latent_dim, emb_dim].
        let mut pinv = vec![0.0_f64; latent_dim * emb_dim];
        for i in 0..latent_dim {
            let g_row = &gram_inv[i * latent_dim..(i + 1) * latent_dim];
            let p_row = &mut pinv[i * emb_dim..(i + 1) * emb_dim];
            for r in 0..emb_dim {
                let w_row = &w_spk[r * latent_dim..(r + 1) * latent_dim];
                let mut acc = 0.0_f64;
                for k in 0..latent_dim {
                    acc += g_row[k] * w_row[k];
                }
                p_row[r] = acc;
            }
        }

        Ok(Self {
            emb_dim,
            latent_dim,
            w_spk,
            pinv,
        })
    }

    /// Pre-projection Mimi speaker latent width (`32` on low-rank models).
    pub const fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// Projects `[frames, emb_dim]` ambient embeddings into `[frames, latent_dim]`
    /// pre-projection latents `z_t = W_spk^+ e_t`.
    ///
    /// # Errors
    ///
    /// Returns an error if `emb.len() != frames * emb_dim`.
    pub fn project_frames(&self, emb: &[f32], frames: usize) -> Result<Vec<f32>> {
        let expected = frames
            .checked_mul(self.emb_dim)
            .ok_or_else(|| anyhow::anyhow!("Frame projection overflow"))?;
        if emb.len() != expected {
            bail!(
                "project_frames len {} != expected {expected} ({frames}x{})",
                emb.len(),
                self.emb_dim
            );
        }
        let mut out = Vec::with_capacity(frames * self.latent_dim);
        for t in 0..frames {
            let src = &emb[t * self.emb_dim..(t + 1) * self.emb_dim];
            for i in 0..self.latent_dim {
                let p_row = &self.pinv[i * self.emb_dim..(i + 1) * self.emb_dim];
                let mut acc = 0.0_f64;
                for (&p, &v) in p_row.iter().zip(src) {
                    acc += p * f64::from(v);
                }
                out.push(acc as f32);
            }
        }
        Ok(out)
    }

    /// Lifts `[frames, latent_dim]` latents back into `[frames, emb_dim]` ambient
    /// prompt embeddings `e_t = W_spk z_t`, guaranteeing zero nullspace energy.
    ///
    /// # Errors
    ///
    /// Returns an error if `latents.len() != frames * latent_dim`.
    pub fn lift_frames(&self, latents: &[f32], frames: usize) -> Result<Vec<f32>> {
        let expected = frames
            .checked_mul(self.latent_dim)
            .ok_or_else(|| anyhow::anyhow!("Frame lift overflow"))?;
        if latents.len() != expected {
            bail!(
                "lift_frames len {} != expected {expected} ({frames}x{})",
                latents.len(),
                self.latent_dim
            );
        }
        let mut out = Vec::with_capacity(frames * self.emb_dim);
        for t in 0..frames {
            let src = &latents[t * self.latent_dim..(t + 1) * self.latent_dim];
            for r in 0..self.emb_dim {
                let w_row = &self.w_spk[r * self.latent_dim..(r + 1) * self.latent_dim];
                let mut acc = 0.0_f64;
                for (&w, &v) in w_row.iter().zip(src) {
                    acc += w * f64::from(v);
                }
                out.push(acc as f32);
            }
        }
        Ok(out)
    }
}

/// Eigendecomposition `A = V diag(values) V^T` of a symmetric `dim x dim` matrix.
///
/// Eigenvectors are stored as columns of `vectors` (row-major `vectors[row * dim + col]`),
/// ordered by descending eigenvalue.
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    pub values: Vec<f64>,
    pub vectors: Vec<f64>,
}

/// Exact low-rank plus isotropic ridge factorization of a $D \times D$ covariance
/// matrix $C = \epsilon I_D + V \operatorname{diag}(\lambda) V^\top$.
///
/// Basis vectors are stored as `rank` contiguous rows of length `dim` for
/// cache-friendly inner products.
#[derive(Debug, Clone)]
pub struct ThinCovFactor {
    pub dim: usize,
    pub rank: usize,
    pub eps: f64,
    pub eigenvalues: Vec<f64>,
    pub basis: Vec<f64>,
}

impl ThinCovFactor {
    /// Builds a regularized covariance factor from row-centered observations
    /// `centered` of shape `(n_rows, dim)` using the exact $n \times n$ Gram
    /// eigendecomposition ($n \ll D$).
    pub fn from_centered_rows(
        centered: &[f64],
        n_rows: usize,
        dim: usize,
        denom: f64,
        eps_rel: f64,
    ) -> Self {
        let denom = denom.max(1.0);
        if n_rows == 0 || dim == 0 {
            return Self {
                dim,
                rank: 0,
                eps: 1e-4,
                eigenvalues: Vec::new(),
                basis: Vec::new(),
            };
        }

        // Form symmetric Gram matrix G = (1 / denom) * X X^T of size n_rows x n_rows.
        let mut gram = vec![0.0_f64; n_rows * n_rows];
        let inv_denom = 1.0 / denom;
        for i in 0..n_rows {
            let row_i = &centered[i * dim..(i + 1) * dim];
            for j in i..n_rows {
                let row_j = &centered[j * dim..(j + 1) * dim];
                let dot: f64 = row_i.iter().zip(row_j).map(|(&a, &b)| a * b).sum();
                let val = dot * inv_denom;
                gram[i * n_rows + j] = val;
                gram[j * n_rows + i] = val;
            }
        }

        let eig = jacobi_symmetric_eigen(&gram, n_rows);
        let trace: f64 = eig.values.iter().copied().filter(|&v| v > 0.0).sum();
        let pos_count = eig.values.iter().filter(|&&v| v > 1e-10).count().max(1);
        let eps = (eps_rel * trace / pos_count as f64).max(1e-5);

        let mut eigenvalues = Vec::with_capacity(pos_count);
        let mut basis = Vec::with_capacity(pos_count * dim);

        for k in 0..n_rows {
            let lam = eig.values[k];
            if lam <= 1e-10 {
                continue;
            }
            let scale = 1.0 / (denom * lam).sqrt();
            let mut vec_d = vec![0.0_f64; dim];
            for i in 0..n_rows {
                let u_ik = eig.vectors[i * n_rows + k] * scale;
                if u_ik.abs() < 1e-16 {
                    continue;
                }
                let row_i = &centered[i * dim..(i + 1) * dim];
                for (dst, &src) in vec_d.iter_mut().zip(row_i) {
                    *dst += u_ik * src;
                }
            }
            // Re-normalize to unit length against accumulated rounding.
            let norm = vec_d.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-10 {
                let inv_norm = 1.0 / norm;
                for v in &mut vec_d {
                    *v *= inv_norm;
                }
                eigenvalues.push(lam);
                basis.extend_from_slice(&vec_d);
            }
        }

        Self {
            dim,
            rank: eigenvalues.len(),
            eps,
            eigenvalues,
            basis,
        }
    }

    /// Applies $C^{\text{power}} x$ exactly in $O(\text{rank} \cdot D)$ time.
    pub fn apply_power(&self, x: &[f64], power: f64) -> Vec<f64> {
        let eps_pow = self.eps.powf(power);
        let mut out: Vec<f64> = x.iter().map(|&v| v * eps_pow).collect();
        for k in 0..self.rank {
            let basis_k = &self.basis[k * self.dim..(k + 1) * self.dim];
            let proj: f64 = basis_k.iter().zip(x).map(|(&b, &v)| b * v).sum();
            let delta = (self.eigenvalues[k] + self.eps).powf(power) - eps_pow;
            let coeff = delta * proj;
            for (dst, &b) in out.iter_mut().zip(basis_k) {
                *dst += coeff * b;
            }
        }
        out
    }
}

/// Computes all eigenvalues and eigenvectors of a symmetric `dim x dim` matrix
/// via cyclic Jacobi rotations in `f64`.
pub fn jacobi_symmetric_eigen(matrix: &[f64], dim: usize) -> SymmetricEigen {
    if dim == 0 {
        return SymmetricEigen {
            values: Vec::new(),
            vectors: Vec::new(),
        };
    }
    if dim == 1 {
        return SymmetricEigen {
            values: vec![matrix[0]],
            vectors: vec![1.0],
        };
    }

    let mut a = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        a[i * dim + i] = matrix[i * dim + i];
        for j in (i + 1)..dim {
            let sym = 0.5 * (matrix[i * dim + j] + matrix[j * dim + i]);
            a[i * dim + j] = sym;
            a[j * dim + i] = sym;
        }
    }

    let mut v = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }

    let max_sweeps = 80;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-14 {
                    continue;
                }

                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * dim + p] = app - t * apq;
                a[q * dim + q] = aqq + t * apq;
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;

                for k in 0..dim {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * dim + p];
                    let akq = a[k * dim + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * dim + p] = new_kp;
                    a[p * dim + k] = new_kp;
                    a[k * dim + q] = new_kq;
                    a[q * dim + k] = new_kq;
                }

                for k in 0..dim {
                    let vkp = v[k * dim + p];
                    let vkq = v[k * dim + q];
                    v[k * dim + p] = c * vkp - s * vkq;
                    v[k * dim + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&i, &j| a[j * dim + j].total_cmp(&a[i * dim + i]));

    let mut values = Vec::with_capacity(dim);
    let mut vectors = vec![0.0_f64; dim * dim];
    for (new_col, &old_col) in order.iter().enumerate() {
        values.push(a[old_col * dim + old_col]);
        for row in 0..dim {
            vectors[row * dim + new_col] = v[row * dim + old_col];
        }
    }

    SymmetricEigen { values, vectors }
}

/// Computes the symmetric positive-definite matrix power $M^{\text{power}}$ by
/// flooring eigenvalues at `floor`.
pub fn spd_matrix_power(matrix: &[f64], dim: usize, power: f64, floor: f64) -> Vec<f64> {
    let eig = jacobi_symmetric_eigen(matrix, dim);
    let scaled_vals: Vec<f64> = eig
        .values
        .iter()
        .map(|&lam| lam.max(floor).powf(power))
        .collect();

    let mut out = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut sum = 0.0_f64;
            for k in 0..dim {
                sum += eig.vectors[i * dim + k] * scaled_vals[k] * eig.vectors[j * dim + k];
            }
            out[i * dim + j] = sum;
            out[j * dim + i] = sum;
        }
    }
    out
}

/// Multiplies row-major matrices `a` (`m x k`) and `b` (`k x n`).
pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        for (p, &a_ip) in a_row.iter().enumerate() {
            if a_ip == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for (dst, &b_pj) in out_row.iter_mut().zip(b_row) {
                *dst += a_ip * b_pj;
            }
        }
    }
    out
}

/// Constructs an orthonormal row basis `Q` (`rank x dim`) spanning `rows`
/// (`n_rows x dim`) using twice-iterated Modified Gram-Schmidt.
pub fn orthonormal_basis_from_rows(
    rows: &[f64],
    n_rows: usize,
    dim: usize,
    tol: f64,
) -> (Vec<f64>, usize) {
    let mut basis: Vec<f64> = Vec::with_capacity(n_rows.min(dim) * dim);
    let mut rank = 0usize;

    for r in 0..n_rows {
        let mut candidate = rows[r * dim..(r + 1) * dim].to_vec();
        // Two passes of Modified Gram-Schmidt ensure machine-precision orthogonality.
        for _ in 0..2 {
            for b_idx in 0..rank {
                let b_row = &basis[b_idx * dim..(b_idx + 1) * dim];
                let dot: f64 = candidate.iter().zip(b_row).map(|(&a, &b)| a * b).sum();
                for (c, &b) in candidate.iter_mut().zip(b_row) {
                    *c -= dot * b;
                }
            }
        }
        let norm = candidate.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > tol {
            let inv = 1.0 / norm;
            for c in &mut candidate {
                *c *= inv;
            }
            basis.extend_from_slice(&candidate);
            rank += 1;
            if rank == dim {
                break;
            }
        }
    }

    (basis, rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_and_spd_power_invert_accurately() {
        let mat = [
            4.0, 1.2, -0.5, 0.2, //
            1.2, 3.0, 0.7, -0.1, //
            -0.5, 0.7, 2.5, 0.4, //
            0.2, -0.1, 0.4, 1.8,
        ];
        let sqrt_m = spd_matrix_power(&mat, 4, 0.5, 1e-12);
        let inv_sqrt_m = spd_matrix_power(&mat, 4, -0.5, 1e-12);
        let recon = matmul(&sqrt_m, &sqrt_m, 4, 4, 4);
        let ident = matmul(&sqrt_m, &inv_sqrt_m, 4, 4, 4);

        for i in 0..16 {
            assert!((recon[i] - mat[i]).abs() < 1e-10);
        }
        for r in 0..4 {
            for c in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((ident[r * 4 + c] - expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn thin_cov_factor_power_round_trips() {
        let dim = 16;
        let rows = [
            1.0, 0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.0, 0.8, -0.1, 0.2, 0.3, -0.5, 0.1, 0.4, -0.2,
            -0.6, 0.2, 0.9, -0.1, 0.4, 0.3, -0.5, 0.2, -0.3, 0.6, -0.1, 0.2, 0.4, -0.2, 0.1, 0.5,
            -0.4, -0.7, -0.7, -0.2, -0.5, 0.1, 0.3, -0.2, -0.5, -0.5, -0.1, -0.5, 0.1, 0.1, -0.5,
            -0.3,
        ];
        let cov = ThinCovFactor::from_centered_rows(&rows, 3, dim, 2.0, 1e-2);
        let x: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.37).sin()).collect();
        let whitened = cov.apply_power(&x, -0.5);
        let restored = cov.apply_power(&whitened, 0.5);
        for (a, b) in x.iter().zip(&restored) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn speaker_subspace_round_trips_and_annihilates_nullspace() {
        let emb_dim = 8usize;
        let latent_dim = 3usize;
        let mut w_spk = vec![0.0_f32; emb_dim * latent_dim];
        for r in 0..emb_dim {
            for c in 0..latent_dim {
                w_spk[r * latent_dim + c] =
                    ((r * 3 + c * 5 + 1) as f32 * 0.41).sin() + if r == c { 1.2 } else { 0.0 };
            }
        }
        let sub = SpeakerSubspace::from_weight(&w_spk, emb_dim, latent_dim)
            .expect("full-rank projection matrix");
        let z_orig = vec![0.4_f32, -0.8, 1.1, -0.2, 0.7, -0.5];
        let emb = sub.lift_frames(&z_orig, 2).expect("lift");
        let z_back = sub.project_frames(&emb, 2).expect("project");
        for (a, b) in z_orig.iter().zip(&z_back) {
            assert!((a - b).abs() < 1e-5, "z mismatch: {a} vs {b}");
        }
        let emb_back = sub.lift_frames(&z_back, 2).expect("re-lift");
        for (a, b) in emb.iter().zip(&emb_back) {
            assert!((a - b).abs() < 1e-5, "emb mismatch: {a} vs {b}");
        }
    }
}
