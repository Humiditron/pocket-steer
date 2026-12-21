/*
######################################################
||                                                  ||
||  File:       spherical.rs                        ||
||  Abstract:   Fréchet mean & Tangent-Space ZCA.   ||
||  Date:       12/16/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Riemannian spherical operations on $S^{D-1}$: exact $\log_p$ / $\exp_p$ maps,
//! iterative weighted Fréchet (Karcher) mean, and voicebank Tangent-Space ZCA
//! whitening/un-whitening for 1D speaker vectors and `--master` timbre lock.

/// Normalizes a vector onto the unit hypersphere $S^{D-1}$, returning
/// `(unit_vector, original_l2_norm)`.
pub fn normalize_unit(v: &[f64]) -> (Vec<f64>, f64) {
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        let mut fallback = vec![0.0_f64; v.len()];
        if !fallback.is_empty() {
            fallback[0] = 1.0;
        }
        return (fallback, 0.0);
    }
    let inv = 1.0 / norm;
    (v.iter().map(|&x| x * inv).collect(), norm)
}

/// Computes the Riemannian logarithmic map $\log_{\text{base}}(\text{target})$
/// in the tangent space $T_{\text{base}} S^{D-1}$.
pub fn spherical_log(base: &[f64], target: &[f64]) -> Vec<f64> {
    let dot: f64 = base
        .iter()
        .zip(target)
        .map(|(&p, &q)| p * q)
        .sum::<f64>()
        .clamp(-1.0, 1.0);
    let theta = dot.acos();
    let scale = if theta < 1e-6 {
        1.0 + (theta * theta) / 6.0
    } else {
        theta / theta.sin()
    };
    base.iter()
        .zip(target)
        .map(|(&p, &q)| scale * (q - dot * p))
        .collect()
}

/// Computes the Riemannian exponential map $\exp_{\text{base}}(\text{tangent}) \in S^{D-1}$.
pub fn spherical_exp(base: &[f64], tangent: &[f64]) -> Vec<f64> {
    let norm = tangent.iter().map(|&u| u * u).sum::<f64>().sqrt();
    if norm < 1e-12 {
        return normalize_unit(base).0;
    }
    let cos_n = norm.cos();
    let sinc_n = norm.sin() / norm;
    let raw: Vec<f64> = base
        .iter()
        .zip(tangent)
        .map(|(&p, &u)| cos_n * p + sinc_n * u)
        .collect();
    normalize_unit(&raw).0
}

/// Computes the weighted Fréchet (Karcher) mean on the unit hypersphere $S^{D-1}$
/// via iterative Riemannian log/exp updates.
pub fn frechet_mean_sphere(unit_vectors: &[&[f64]], weights: &[f64], dim: usize) -> Vec<f64> {
    if unit_vectors.is_empty() || dim == 0 {
        return vec![0.0_f64; dim];
    }
    let total_w: f64 = weights.iter().copied().filter(|&w| w > 0.0).sum();
    if total_w <= 1e-12 {
        return normalize_unit(unit_vectors[0]).0;
    }

    // Initialize at the normalized weighted extrinsic mean.
    let mut mean = vec![0.0_f64; dim];
    for (&vec_i, &w) in unit_vectors.iter().zip(weights) {
        if w <= 0.0 {
            continue;
        }
        let nw = w / total_w;
        for (m, &v) in mean.iter_mut().zip(vec_i) {
            *m += nw * v;
        }
    }
    mean = normalize_unit(&mean).0;

    for _ in 0..32 {
        let mut step = vec![0.0_f64; dim];
        for (&vec_i, &w) in unit_vectors.iter().zip(weights) {
            if w <= 0.0 {
                continue;
            }
            let nw = w / total_w;
            let log_i = spherical_log(&mean, vec_i);
            for (s, &u) in step.iter_mut().zip(&log_i) {
                *s += nw * u;
            }
        }
        let step_norm = step.iter().map(|&u| u * u).sum::<f64>().sqrt();
        mean = spherical_exp(&mean, &step);
        if step_norm < 1e-7 {
            break;
        }
    }
    mean
}

/// Applies a Riemannian spherical geodesic pull of each active anchor frame
/// toward a master speaker centroid, replacing ad-hoc Euclidean delta + L2 renorm.
pub fn pull_toward_master_riemannian(
    emb: &mut [f32],
    frames: usize,
    emb_dim: usize,
    master_mean: &[f32],
    pull: f32,
) {
    let alpha = f64::from(pull.clamp(0.0, 1.0));
    if alpha <= 0.0 || frames == 0 || emb_dim == 0 {
        return;
    }

    let master_f64: Vec<f64> = master_mean.iter().map(|&v| f64::from(v)).collect();
    let (master_unit, _) = normalize_unit(&master_f64);

    let active = frames.saturating_sub(1).max(1);
    let mut anchor_mean = vec![0.0_f64; emb_dim];
    for f in 0..active {
        let slice = &emb[f * emb_dim..(f + 1) * emb_dim];
        for (m, &v) in anchor_mean.iter_mut().zip(slice) {
            *m += f64::from(v) / active as f64;
        }
    }
    let (anchor_unit, _) = normalize_unit(&anchor_mean);

    // Geodesic step from anchor centroid toward master centroid on S^{D-1}.
    let tangent_shift = spherical_log(&anchor_unit, &master_unit);
    let scaled_shift: Vec<f64> = tangent_shift.iter().map(|&u| alpha * u).collect();

    for f in 0..active {
        let frame = &mut emb[f * emb_dim..(f + 1) * emb_dim];
        let frame_f64: Vec<f64> = frame.iter().map(|&v| f64::from(v)).collect();
        let (frame_unit, orig_norm) = normalize_unit(&frame_f64);

        // Project the geodesic tangent onto T_{frame_unit} S^{D-1} and map via exp.
        let dot: f64 = frame_unit
            .iter()
            .zip(&scaled_shift)
            .map(|(&p, &u)| p * u)
            .sum();
        let proj_tan: Vec<f64> = frame_unit
            .iter()
            .zip(&scaled_shift)
            .map(|(&p, &u)| u - dot * p)
            .collect();
        let moved_unit = spherical_exp(&frame_unit, &proj_tan);

        for (dst, &v) in frame.iter_mut().zip(&moved_unit) {
            *dst = (v * orig_norm) as f32;
        }
    }
}

/// Converts raw emotion percentages and `mix_gain` into convex weights `[w_0, w_1, ...]`.
pub fn effective_convex_weights(raw_weights: &[f64], mix_gain: f64) -> Vec<f64> {
    let total: f64 = raw_weights.iter().copied().sum::<f64>().max(1e-12);
    let g = mix_gain.clamp(0.0, 1.0);
    let mut out = vec![0.0_f64; raw_weights.len()];
    let mut sec_sum = 0.0_f64;
    for i in 1..raw_weights.len() {
        let w = g * (raw_weights[i] / total);
        out[i] = w;
        sec_sum += w;
    }
    out[0] = (1.0 - sec_sum).max(0.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_log_exp_round_trips() {
        let (p, _) = normalize_unit(&[1.0, 0.2, -0.3, 0.5]);
        let (q, _) = normalize_unit(&[0.4, -0.7, 0.6, 0.2]);
        let tan = spherical_log(&p, &q);
        let recon = spherical_exp(&p, &tan);
        for (a, b) in q.iter().zip(&recon) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn frechet_mean_of_symmetric_pair_is_midpoint() {
        let (a, _) = normalize_unit(&[1.0, 1.0, 0.0, 0.0]);
        let (b, _) = normalize_unit(&[1.0, -1.0, 0.0, 0.0]);
        let mean = frechet_mean_sphere(&[&a, &b], &[0.5, 0.5], 4);
        assert!((mean[0] - 1.0).abs() < 1e-10);
        assert!(mean[1].abs() < 1e-10);
    }
}
