/*
######################################################
||                                                  ||
||  File:       coral.rs                            ||
||  Abstract:   Full-covariance CORAL alignment.    ||
||  Date:       12/16/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Full-covariance CORAL (Correlation Alignment) replacing diagonal per-channel
//! AdaIN so cross-channel acoustic relationships (such as formant spacing vs.
//! fundamental pitch) remain coupled during emotion mixing.

use crate::math::linalg::ThinCovFactor;

/// Aligns the active frames of `primary_emb` from `primary_cov` toward a
/// weighted combination of target covariances via regularized CORAL:
///
/// $$x_f' = \mu_{\text{out}} + \sum_j w_j \, C_j^{\alpha / 2} C_s^{-\alpha / 2} (x_f - \mu_s)$$
///
/// where $\alpha \in [0, 1]$ smoothly controls covariance transfer strength
/// (`alpha = 1.0` gives exact full CORAL $C_t^{1/2} C_s^{-1/2}$; `alpha = 0.0`
/// preserves source covariance).
#[expect(
    clippy::too_many_arguments,
    reason = "explicit math inputs avoid wrapper indirection"
)]
pub fn coral_align_frames(
    primary_emb: &[f32],
    total_frames: usize,
    emb_dim: usize,
    primary_mean: &[f64],
    primary_cov: &ThinCovFactor,
    target_mean: &[f64],
    secondary_covs: &[(&ThinCovFactor, f64)],
    var_strength: f32,
) -> Vec<f32> {
    let mut out = primary_emb.to_vec();
    let active_frames = total_frames.saturating_sub(2).max(1);
    let alpha = f64::from(var_strength.clamp(0.0, 1.0));
    let half_alpha = 0.5 * alpha;

    let sec_total_w: f64 = secondary_covs.iter().map(|&(_, w)| w).sum();
    let primary_keep_w = (1.0 - sec_total_w).max(0.0);

    for f in 0..active_frames {
        let frame_slice = &primary_emb[f * emb_dim..(f + 1) * emb_dim];
        let centered: Vec<f64> = frame_slice
            .iter()
            .zip(primary_mean)
            .map(|(&v, &m)| f64::from(v) - m)
            .collect();

        let aligned = if alpha <= 1e-6 || sec_total_w <= 1e-6 {
            centered
        } else {
            let whitened = primary_cov.apply_power(&centered, -half_alpha);
            let mut blended = vec![0.0_f64; emb_dim];
            if primary_keep_w > 0.0 {
                for (dst, &c) in blended.iter_mut().zip(&centered) {
                    *dst += primary_keep_w * c;
                }
            }
            for &(sec_cov, w) in secondary_covs {
                if w <= 0.0 {
                    continue;
                }
                let colored = sec_cov.apply_power(&whitened, half_alpha);
                for (dst, &val) in blended.iter_mut().zip(&colored) {
                    *dst += w * val;
                }
            }
            blended
        };

        let out_slice = &mut out[f * emb_dim..(f + 1) * emb_dim];
        for ((dst, &val), &m_out) in out_slice.iter_mut().zip(&aligned).zip(target_mean) {
            *dst = (m_out + val) as f32;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coral_matches_target_cross_channel_correlation() {
        let dim = 4;
        let n_frames = 12; // 10 active frames + 2 trailing pause frames
                           // Source: uncorrelated channels 0 and 1.
        let mut src = vec![0.0_f32; n_frames * dim];
        // Target: strongly correlated channels 0 and 1.
        let mut tgt = vec![0.0_f32; n_frames * dim];
        for f in 0..10 {
            let a = if f % 2 == 0 { 1.0 } else { -1.0 };
            let b = if (f / 2) % 2 == 0 { 0.8 } else { -0.8 };
            src[f * dim] = a;
            src[f * dim + 1] = b;
            src[f * dim + 2] = 0.2 * a;
            src[f * dim + 3] = -0.2 * b;

            tgt[f * dim] = a;
            tgt[f * dim + 1] = 0.9 * a + 0.1 * b;
            tgt[f * dim + 2] = 0.2 * a;
            tgt[f * dim + 3] = -0.2 * b;
        }

        let src_c: Vec<f64> = src[..10 * dim].iter().map(|&v| f64::from(v)).collect();
        let tgt_c: Vec<f64> = tgt[..10 * dim].iter().map(|&v| f64::from(v)).collect();
        let src_cov = ThinCovFactor::from_centered_rows(&src_c, 10, dim, 9.0, 1e-4);
        let tgt_cov = ThinCovFactor::from_centered_rows(&tgt_c, 10, dim, 9.0, 1e-4);
        let zero_mean = vec![0.0_f64; dim];

        let aligned = coral_align_frames(
            &src,
            n_frames,
            dim,
            &zero_mean,
            &src_cov,
            &zero_mean,
            &[(&tgt_cov, 1.0)],
            1.0,
        );

        // Compute empirical correlation between channels 0 and 1 after CORAL.
        let mut cov01 = 0.0_f64;
        let mut var0 = 0.0_f64;
        let mut var1 = 0.0_f64;
        for f in 0..10 {
            let x0 = f64::from(aligned[f * dim]);
            let x1 = f64::from(aligned[f * dim + 1]);
            cov01 += x0 * x1;
            var0 += x0 * x0;
            var1 += x1 * x1;
        }
        let corr = cov01 / (var0.sqrt() * var1.sqrt());
        assert!(
            corr > 0.9,
            "expected strong positive correlation, got {corr}"
        );
    }
}
