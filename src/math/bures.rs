/*
######################################################
||                                                  ||
||  File:       bures.rs                            ||
||  Abstract:   Gaussian Wasserstein-2 barycenter.  ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Subspace-exact Gaussian Wasserstein-2 (Bures) barycenter for multi-frame
//! voice prompts.
//!
//! Models each prompt's active frames as a multivariate Gaussian
//! $\mathcal{N}(\mu_i, \Sigma_i)$, solves the Alvarez-Esteban / Agueh-Carlier
//! Bures fixed-point iteration inside the joint span of active centered frames
//! ($r \le \sum T_i \ll D$), and applies the exact Gaussian Monge optimal
//! transport map to the primary anchor's frames.

use crate::math::linalg::matmul;
use crate::math::linalg::orthonormal_basis_from_rows;
use crate::math::linalg::spd_matrix_power;

/// Read-only view of a single multi-frame voice prompt distribution.
pub struct PromptDistView<'a> {
    pub emb: &'a [f32],
    pub total_frames: usize,
    pub mean: &'a [f64],
    pub weight: f64,
}

/// Computes the Gaussian Wasserstein-2 (Bures) barycenter across `prompts` and
/// transports the primary prompt (`prompts[0]`) onto the barycenter covariance
/// centered at `target_mean` via the exact Monge optimal transport map.
pub fn bures_barycenter_steer(
    prompts: &[PromptDistView<'_>],
    emb_dim: usize,
    target_mean: &[f64],
) -> Vec<f32> {
    if prompts.is_empty() || emb_dim == 0 {
        return Vec::new();
    }
    let primary = &prompts[0];
    if prompts.len() == 1 {
        return primary.emb.to_vec();
    }

    // Normalize weights to sum to 1.
    let w_sum: f64 = prompts.iter().map(|p| p.weight.max(0.0)).sum();
    if w_sum <= 1e-12 {
        return primary.emb.to_vec();
    }
    let weights: Vec<f64> = prompts.iter().map(|p| p.weight.max(0.0) / w_sum).collect();

    // Collect centered active frames from all prompts to build their joint span Q (r x D).
    let mut stacked_centered = Vec::new();
    let mut per_prompt_centered: Vec<(Vec<f64>, usize)> = Vec::with_capacity(prompts.len());
    let mut total_rows = 0usize;

    for prompt in prompts {
        let active = prompt.total_frames.saturating_sub(2).max(1);
        let mut centered = Vec::with_capacity(active * emb_dim);
        for f in 0..active {
            let slice = &prompt.emb[f * emb_dim..(f + 1) * emb_dim];
            for (&v, &m) in slice.iter().zip(prompt.mean) {
                centered.push(f64::from(v) - m);
            }
        }
        stacked_centered.extend_from_slice(&centered);
        per_prompt_centered.push((centered, active));
        total_rows += active;
    }

    let max_row_norm = stacked_centered
        .chunks_exact(emb_dim)
        .map(|row| row.iter().map(|&v| v * v).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max);
    let basis_tol = (1e-5 * max_row_norm).max(1e-7);
    let (basis_q, rank) =
        orthonormal_basis_from_rows(&stacked_centered, total_rows, emb_dim, basis_tol);
    if rank == 0 {
        return primary.emb.to_vec();
    }

    // Project each prompt's centered frames into Q and form r x r empirical covariances.
    let mut raw_covs: Vec<Vec<f64>> = Vec::with_capacity(prompts.len());
    let mut trace_sum = 0.0_f64;

    for (centered, active) in &per_prompt_centered {
        let proj = project_rows_onto_basis(centered, *active, emb_dim, &basis_q, rank);
        let denom = (active.saturating_sub(1)).max(1) as f64;
        let inv_denom = 1.0 / denom;
        let mut cov = vec![0.0_f64; rank * rank];
        for f in 0..*active {
            let p_row = &proj[f * rank..(f + 1) * rank];
            for i in 0..rank {
                let pi = p_row[i] * inv_denom;
                for j in i..rank {
                    cov[i * rank + j] += pi * p_row[j];
                }
            }
        }
        for i in 0..rank {
            trace_sum += cov[i * rank + i];
            for j in (i + 1)..rank {
                cov[j * rank + i] = cov[i * rank + j];
            }
        }
        raw_covs.push(cov);
    }

    // Add uniform adaptive ridge epsilon * I_r so every covariance is strictly SPD.
    let avg_var = trace_sum / (prompts.len() * rank).max(1) as f64;
    let eps = (1e-2 * avg_var).max(1e-5);
    for cov in &mut raw_covs {
        for i in 0..rank {
            cov[i * rank + i] += eps;
        }
    }

    // Solve the Bures-Wasserstein barycenter fixed-point iteration in r x r space.
    let bary_cov = solve_bures_fixed_point(&raw_covs, &weights, rank, eps);

    // Exact Gaussian Monge OT map from Sigma_0 to bary_cov in subspace Q:
    //   T_sub = Sigma_0^{-1/2} (Sigma_0^{1/2} S_bary Sigma_0^{1/2})^{1/2} Sigma_0^{-1/2}
    let s0_half = spd_matrix_power(&raw_covs[0], rank, 0.5, eps * 0.1);
    let s0_inv_half = spd_matrix_power(&raw_covs[0], rank, -0.5, eps * 0.1);
    let mid = matmul(
        &matmul(&s0_half, &bary_cov, rank, rank, rank),
        &s0_half,
        rank,
        rank,
        rank,
    );
    let mid_half = spd_matrix_power(&mid, rank, 0.5, eps * 0.1);
    let transport_sub = matmul(
        &matmul(&s0_inv_half, &mid_half, rank, rank, rank),
        &s0_inv_half,
        rank,
        rank,
        rank,
    );

    // Apply T_sub on Q and identity on Q_perp (where both Sigma_0 and bary_cov are eps * I).
    let mut out = primary.emb.to_vec();
    let (primary_centered, primary_active) = &per_prompt_centered[0];
    let mut p_coord = vec![0.0_f64; rank];
    let mut mapped_coord = vec![0.0_f64; rank];

    for f in 0..*primary_active {
        let c_f = &primary_centered[f * emb_dim..(f + 1) * emb_dim];

        // Project c_f onto Q: p = Q c_f.
        for r in 0..rank {
            let q_row = &basis_q[r * emb_dim..(r + 1) * emb_dim];
            p_coord[r] = q_row.iter().zip(c_f).map(|(&q, &c)| q * c).sum();
        }

        // Compute delta_p = (T_sub - I) p so c_f' = c_f + Q^T (T_sub p - p).
        for i in 0..rank {
            let t_row = &transport_sub[i * rank..(i + 1) * rank];
            let tp: f64 = t_row.iter().zip(&p_coord).map(|(&t, &p)| t * p).sum();
            mapped_coord[i] = tp - p_coord[i];
        }

        let out_slice = &mut out[f * emb_dim..(f + 1) * emb_dim];
        for d in 0..emb_dim {
            let mut delta_d = 0.0_f64;
            for r in 0..rank {
                delta_d += basis_q[r * emb_dim + d] * mapped_coord[r];
            }
            out_slice[d] = (target_mean[d] + c_f[d] + delta_d) as f32;
        }
    }

    out
}

fn project_rows_onto_basis(
    rows: &[f64],
    n_rows: usize,
    dim: usize,
    basis_q: &[f64],
    rank: usize,
) -> Vec<f64> {
    let mut proj = vec![0.0_f64; n_rows * rank];
    for f in 0..n_rows {
        let row = &rows[f * dim..(f + 1) * dim];
        let dst = &mut proj[f * rank..(f + 1) * rank];
        for r in 0..rank {
            let q_row = &basis_q[r * dim..(r + 1) * dim];
            dst[r] = q_row.iter().zip(row).map(|(&q, &v)| q * v).sum();
        }
    }
    proj
}

fn solve_bures_fixed_point(
    covs: &[Vec<f64>],
    weights: &[f64],
    rank: usize,
    floor: f64,
) -> Vec<f64> {
    // Initialize S_0 = sum_i w_i Sigma_i (Euclidean mean is a warm SPD starting point).
    let mut s = vec![0.0_f64; rank * rank];
    for (cov, &w) in covs.iter().zip(weights) {
        if w <= 0.0 {
            continue;
        }
        for (dst, &val) in s.iter_mut().zip(cov) {
            *dst += w * val;
        }
    }

    for _ in 0..15 {
        let s_half = spd_matrix_power(&s, rank, 0.5, floor * 0.1);
        let s_inv_half = spd_matrix_power(&s, rank, -0.5, floor * 0.1);

        let mut m_sum = vec![0.0_f64; rank * rank];
        for (cov, &w) in covs.iter().zip(weights) {
            if w <= 0.0 {
                continue;
            }
            let inner = matmul(
                &matmul(&s_half, cov, rank, rank, rank),
                &s_half,
                rank,
                rank,
                rank,
            );
            let inner_half = spd_matrix_power(&inner, rank, 0.5, floor * 0.1);
            for (dst, &val) in m_sum.iter_mut().zip(&inner_half) {
                *dst += w * val;
            }
        }

        let m_sq = matmul(&m_sum, &m_sum, rank, rank, rank);
        let mut s_next = matmul(
            &matmul(&s_inv_half, &m_sq, rank, rank, rank),
            &s_inv_half,
            rank,
            rank,
            rank,
        );

        // Enforce exact symmetry and measure relative Frobenius step.
        let mut diff_sq = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        for i in 0..rank {
            for j in i..rank {
                let sym = 0.5 * (s_next[i * rank + j] + s_next[j * rank + i]);
                s_next[i * rank + j] = sym;
                s_next[j * rank + i] = sym;
                let d = sym - s[i * rank + j];
                let mult = if i == j { 1.0 } else { 2.0 };
                diff_sq += mult * d * d;
                norm_sq += mult * s[i * rank + j] * s[i * rank + j];
            }
        }
        s = s_next;
        if diff_sq.sqrt() <= 1e-5 * norm_sq.sqrt().max(1e-12) {
            break;
        }
    }

    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bures_barycenter_of_diagonal_gaussians_interpolates_stds() {
        // For commuting covariances diag(a^2) and diag(b^2), the exact Bures
        // barycenter with weights (0.5, 0.5) has standard deviation (a + b) / 2,
        // i.e. variance ((a + b) / 2)^2.
        let cov_a = vec![1.0, 0.0, 0.0, 4.0]; // stds = (1, 2)
        let cov_b = vec![9.0, 0.0, 0.0, 16.0]; // stds = (3, 4)
        let bary = solve_bures_fixed_point(&[cov_a, cov_b], &[0.5, 0.5], 2, 1e-9);
        assert!(
            (bary[0] - 4.0).abs() < 1e-4,
            "expected 2^2=4.0, got {}",
            bary[0]
        );
        assert!(
            (bary[3] - 9.0).abs() < 1e-4,
            "expected 3^2=9.0, got {}",
            bary[3]
        );
        assert!(bary[1].abs() < 1e-6);
    }

    #[test]
    fn bures_steer_preserves_identity_when_secondary_weight_is_zero() {
        let dim = 6;
        let frames = 8;
        let emb_a: Vec<f32> = (0..frames * dim).map(|i| (i as f32 * 0.23).sin()).collect();
        let emb_b: Vec<f32> = (0..frames * dim).map(|i| (i as f32 * 0.41).cos()).collect();
        let mut mean_a = vec![0.0_f64; dim];
        let mut mean_b = vec![0.0_f64; dim];
        for f in 0..6 {
            for d in 0..dim {
                mean_a[d] += f64::from(emb_a[f * dim + d]) / 6.0;
                mean_b[d] += f64::from(emb_b[f * dim + d]) / 6.0;
            }
        }
        let steered = bures_barycenter_steer(
            &[
                PromptDistView {
                    emb: &emb_a,
                    total_frames: frames,
                    mean: &mean_a,
                    weight: 1.0,
                },
                PromptDistView {
                    emb: &emb_b,
                    total_frames: frames,
                    mean: &mean_b,
                    weight: 0.0,
                },
            ],
            dim,
            &mean_a,
        );
        for (x, y) in emb_a.iter().zip(&steered) {
            assert!((x - y).abs() < 1e-4, "identity drift: {x} vs {y}");
        }
    }
}
