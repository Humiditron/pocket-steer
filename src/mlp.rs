/*
######################################################
||                                                  ||
||  File:       mlp.rs                              ||
||  Abstract:   Residual Pre-LN Style-Stat MLP.     ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Pure-Rust inference and on-manifold real-anchor steering for the
//! `SPEC-TTS-MLP-001` Residual Pre-LN Low-Rank Delta MLP
//! (`IN_DIM -> d_h -> L x ResBlock(d_h) -> k`).
//!
//! Loads `<profile>_mlp_<model>.safetensors`, validates all tensor shapes and
//! finiteness up front, predicts low-rank PCA weights over per-channel
//! `[Δmean, Δlog_std]` style statistics, and applies bounded AdaIN steering
//! with per-frame L2 norm shell safety onto a real `neutral_mid` voice anchor.

use std::path::Path;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use safetensors::SafeTensors;

use crate::config::IN_DIM;
use crate::math::SpeakerSubspace;

const LAYER_NORM_EPS: f32 = 1e-5;
const STYLE_STAT_ROWS: usize = 2;
const DEFAULT_LOG_STD_CLAMP: f32 = 0.35;
const DEFAULT_NORM_BAND_MIN: f32 = 0.85;
const DEFAULT_NORM_BAND_MAX: f32 = 1.15;
const NORM_EPS: f32 = 1e-6;

struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LinearLayer {
    fn from_tensors(st: &SafeTensors<'_>, prefix: &str) -> Result<Self> {
        let (weight, w_shape) = read_f32_tensor(st, &format!("{prefix}.weight"))?;
        let (bias, b_shape) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
        if w_shape.len() != 2 || b_shape.len() != 1 || w_shape[0] != b_shape[0] {
            bail!("Invalid linear layer shapes for '{prefix}': W={w_shape:?}, b={b_shape:?}");
        }
        Ok(Self {
            in_dim: w_shape[1],
            out_dim: w_shape[0],
            weight,
            bias,
        })
    }

    fn forward(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_dim {
            bail!("Linear input len {} != expected {}", x.len(), self.in_dim);
        }
        let mut out = self.bias.clone();
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0.0_f32;
            for (&w, &v) in row.iter().zip(x) {
                acc += w * v;
            }
            *dst += acc;
        }
        Ok(out)
    }
}

struct LayerNormLayer {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormLayer {
    fn from_tensors(st: &SafeTensors<'_>, prefix: &str) -> Result<Self> {
        let (weight, w_shape) = read_f32_tensor(st, &format!("{prefix}.weight"))?;
        let (bias, b_shape) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
        if w_shape.len() != 1 || b_shape != w_shape {
            bail!("Invalid LayerNorm shapes for '{prefix}': W={w_shape:?}, b={b_shape:?}");
        }
        Ok(Self {
            dim: w_shape[0],
            weight,
            bias,
        })
    }

    fn forward(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.dim {
            bail!("LayerNorm input len {} != expected {}", x.len(), self.dim);
        }
        let inv_n = 1.0_f32 / self.dim as f32;
        let mean = x.iter().copied().sum::<f32>() * inv_n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let inv_std = 1.0_f32 / (var + LAYER_NORM_EPS).sqrt();
        let mut out = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            out.push((x[i] - mean) * inv_std * self.weight[i] + self.bias[i]);
        }
        Ok(out)
    }
}

struct ResPreLnBlock {
    norm: LayerNormLayer,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

impl ResPreLnBlock {
    fn forward(&self, h: &[f32]) -> Result<Vec<f32>> {
        let normed = self.norm.forward(h)?;
        let mut z = self.fc1.forward(&normed)?;
        for v in &mut z {
            *v = silu(*v);
        }
        let proj = self.fc2.forward(&z)?;
        let mut out = Vec::with_capacity(h.len());
        for (&a, &b) in h.iter().zip(&proj) {
            out.push(a + b);
        }
        Ok(out)
    }
}

/// Loaded `SPEC-TTS-MLP-001` Residual Pre-LN Style-Stat Delta MLP checkpoint.
pub struct EmotionDeltaMlp {
    in_proj: LinearLayer,
    blocks: Vec<ResPreLnBlock>,
    out_norm: LayerNormLayer,
    out_head: LinearLayer,
    pca_basis: Vec<f32>,
    delta_zero: Vec<f32>,
    subspace: Option<SpeakerSubspace>,
    prompt_dim: usize,
    steer_dim: usize,
    rank_k: usize,
    log_std_clamp: f32,
    norm_band_min: f32,
    norm_band_max: f32,
}

impl EmotionDeltaMlp {
    /// Loads and validates a `<profile>_mlp_<model>.safetensors` checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, contains non-finite values,
    /// is an older frame-space checkpoint that must be retrained, or has shapes
    /// incompatible with `expected_emb_dim` and `IN_DIM`.
    pub fn load(path: &Path, expected_emb_dim: usize) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read MLP checkpoint '{}'", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("Invalid safetensors archive '{}'", path.display()))?;

        let in_proj = LinearLayer::from_tensors(&st, "in_proj")?;
        if in_proj.in_dim != IN_DIM {
            bail!(
                "MLP '{}' expects {} emotion axes, but repo IN_DIM={IN_DIM}",
                path.display(),
                in_proj.in_dim
            );
        }
        let hidden_dim = in_proj.out_dim;

        let mut blocks = Vec::new();
        for idx in 0..8 {
            let prefix = format!("blocks.{idx}");
            if st.tensor(&format!("{prefix}.norm.weight")).is_err() {
                break;
            }
            let norm = LayerNormLayer::from_tensors(&st, &format!("{prefix}.norm"))?;
            let fc1 = LinearLayer::from_tensors(&st, &format!("{prefix}.fc1"))?;
            let fc2 = LinearLayer::from_tensors(&st, &format!("{prefix}.fc2"))?;
            if norm.dim != hidden_dim
                || fc1.in_dim != hidden_dim
                || fc1.out_dim != hidden_dim
                || fc2.in_dim != hidden_dim
                || fc2.out_dim != hidden_dim
            {
                bail!("Block {idx} dimension mismatch against hidden_dim={hidden_dim}");
            }
            blocks.push(ResPreLnBlock { norm, fc1, fc2 });
        }
        if blocks.is_empty() {
            bail!("MLP '{}' contains zero residual blocks", path.display());
        }

        let out_norm = LayerNormLayer::from_tensors(&st, "out_norm")?;
        let out_head = LinearLayer::from_tensors(&st, "out_head")?;
        if out_norm.dim != hidden_dim || out_head.in_dim != hidden_dim {
            bail!("MLP output head dimension mismatch against hidden_dim={hidden_dim}");
        }
        let rank_k = out_head.out_dim;

        let (_mean_prompt, mu_shape) = read_f32_tensor(&st, "mean_prompt")?;
        let (pca_basis, pca_shape) = read_f32_tensor(&st, "pca_basis")?;
        let (delta_zero, dz_shape) = read_f32_tensor(&st, "delta_zero")?;

        let steer_dim = if let Ok(t) = st.tensor("prompt_shape") {
            let dims: Vec<i64> = t
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect();
            if dims.len() != 2 || dims[0] != STYLE_STAT_ROWS as i64 || dims[1] <= 0 {
                bail!(
                    "Invalid prompt_shape {dims:?} in MLP checkpoint '{}'",
                    path.display()
                );
            }
            dims[1] as usize
        } else if mu_shape.len() == 1 && mu_shape[0].is_multiple_of(STYLE_STAT_ROWS) {
            mu_shape[0] / STYLE_STAT_ROWS
        } else {
            bail!(
                "MLP checkpoint '{}' has stat_dim={mu_shape:?}; expected [2 * steer_dim]. \
                 Re-run `train_emotion_mlp.py`.",
                path.display()
            );
        };

        let subspace = if st.tensor("speaker_proj_weight").is_ok() {
            let (w_spk, w_shape) = read_f32_tensor(&st, "speaker_proj_weight")?;
            if w_shape != [expected_emb_dim, steer_dim] {
                bail!(
                    "MLP '{}' has speaker_proj_weight {w_shape:?}, \
                     expected [{expected_emb_dim}, {steer_dim}]",
                    path.display()
                );
            }
            Some(SpeakerSubspace::from_weight(
                &w_spk,
                expected_emb_dim,
                steer_dim,
            )?)
        } else if steer_dim != expected_emb_dim {
            bail!(
                "MLP '{}' has steer_dim={steer_dim} != emb_dim={expected_emb_dim} \
                 without speaker_proj_weight",
                path.display()
            );
        } else {
            None
        };

        let expected_stat_dim = STYLE_STAT_ROWS * steer_dim;
        if mu_shape != [expected_stat_dim] {
            bail!(
                "MLP checkpoint '{}' has stat_dim={mu_shape:?}, expected [{expected_stat_dim}] \
                 ([Δmean, Δlog_std]). Re-run `train-mlp` to upgrade the checkpoint.",
                path.display()
            );
        }
        if dz_shape != [rank_k] || pca_shape != [expected_stat_dim, rank_k] {
            bail!(
                "Invalid pca_basis {pca_shape:?} or delta_zero {dz_shape:?} \
                 shape for rank_k={rank_k}"
            );
        }

        let log_std_clamp = if let Ok((vals, _)) = read_f32_tensor(&st, "log_std_clamp") {
            vals.first().copied().unwrap_or(DEFAULT_LOG_STD_CLAMP)
        } else {
            DEFAULT_LOG_STD_CLAMP
        };
        if !log_std_clamp.is_finite() || log_std_clamp <= 0.0 || log_std_clamp > 1.0 {
            bail!("Invalid log_std_clamp={log_std_clamp} (expected in (0.0, 1.0])");
        }

        let (norm_band_min, norm_band_max) =
            if let Ok((vals, _)) = read_f32_tensor(&st, "norm_band") {
                if vals.len() == 2 {
                    (vals[0], vals[1])
                } else {
                    (DEFAULT_NORM_BAND_MIN, DEFAULT_NORM_BAND_MAX)
                }
            } else {
                (DEFAULT_NORM_BAND_MIN, DEFAULT_NORM_BAND_MAX)
            };
        if !norm_band_min.is_finite()
            || !norm_band_max.is_finite()
            || norm_band_min <= 0.0
            || norm_band_min > norm_band_max
        {
            bail!("Invalid norm_band=[{norm_band_min}, {norm_band_max}]");
        }

        Ok(Self {
            in_proj,
            blocks,
            out_norm,
            out_head,
            pca_basis,
            delta_zero,
            subspace,
            prompt_dim: expected_emb_dim,
            steer_dim,
            rank_k,
            log_std_clamp,
            norm_band_min,
            norm_band_max,
        })
    }

    /// Returns the PCA rank `k` of this checkpoint.
    pub const fn rank_k(&self) -> usize {
        self.rank_k
    }

    /// Runs the unanchored forward pass `f_theta(x)` for normalized inputs `x` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns an error if any input or intermediate activation is non-finite.
    pub fn raw_delta(&self, x: &[f32; IN_DIM]) -> Result<Vec<f32>> {
        if !x.iter().all(|v| v.is_finite()) {
            bail!("Normalized emotion vector contains NaN or Inf");
        }
        let mut h = self.in_proj.forward(x)?;
        for v in &mut h {
            *v = silu(*v);
        }
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        let normed = self.out_norm.forward(&h)?;
        let delta = self.out_head.forward(&normed)?;
        if !delta.iter().all(|v| v.is_finite()) {
            bail!("MLP forward pass produced non-finite delta");
        }
        Ok(delta)
    }

    /// Steers a real, on-manifold voice anchor (`[anchor_frames, d_p]`) using
    /// bounded per-channel `[Δmean, Δlog_std]` style deltas reconstructed from
    /// the low-rank PCA bottleneck, with per-frame L2 norm shell safety.
    ///
    /// Guarantees exact bit-for-bit recovery of `anchor_emb` when all sliders
    /// are `0`.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions mismatch or forward inference produces
    /// non-finite values.
    pub fn steer_anchor(
        &self,
        sliders: &[u8; IN_DIM],
        anchor_emb: &[f32],
        anchor_frames: usize,
        anchor_mean: &[f64],
    ) -> Result<Vec<f32>> {
        if sliders[1..].iter().all(|&u| u == 0) {
            return Ok(anchor_emb.to_vec());
        }
        let mut x = [0.0_f32; IN_DIM];
        for (dst, &u) in x.iter_mut().zip(sliders) {
            *dst = f32::from(u) / 255.0_f32;
        }
        let raw = self.raw_delta(&x)?;
        let stat_delta =
            reconstruct_style_delta(&self.pca_basis, &raw, &self.delta_zero, self.steer_dim)
                .map_err(|msg| anyhow::anyhow!(msg))?;
        let d_mean = &stat_delta[..self.steer_dim];
        let d_log_std = &stat_delta[self.steer_dim..];
        if let Some(ref sub) = self.subspace {
            let anchor_z = sub.project_frames(anchor_emb, anchor_frames)?;
            let active = anchor_frames.saturating_sub(2).max(1);
            let mut z_mean = vec![0.0_f64; self.steer_dim];
            for f in 0..active {
                let row = &anchor_z[f * self.steer_dim..(f + 1) * self.steer_dim];
                for (m, &v) in z_mean.iter_mut().zip(row) {
                    *m += f64::from(v);
                }
            }
            let inv_active = 1.0_f64 / active as f64;
            for m in &mut z_mean {
                *m *= inv_active;
            }
            let steered_z = apply_style_delta_to_anchor(
                &anchor_z,
                anchor_frames,
                self.steer_dim,
                &z_mean,
                d_mean,
                d_log_std,
                self.log_std_clamp,
                self.norm_band_min,
                self.norm_band_max,
            )
            .map_err(|msg| anyhow::anyhow!(msg))?;
            sub.lift_frames(&steered_z, anchor_frames)
        } else {
            if anchor_emb.len() != anchor_frames * self.prompt_dim {
                bail!(
                    "anchor_emb len {} != expected {}",
                    anchor_emb.len(),
                    anchor_frames * self.prompt_dim
                );
            }
            apply_style_delta_to_anchor(
                anchor_emb,
                anchor_frames,
                self.prompt_dim,
                anchor_mean,
                d_mean,
                d_log_std,
                self.log_std_clamp,
                self.norm_band_min,
                self.norm_band_max,
            )
            .map_err(|msg| anyhow::anyhow!(msg))
        }
    }
}

/// Reconstructs `[Δmean, Δlog_std]` (`2 * d_p`) from anchored PCA coefficients.
///
/// # Errors
///
/// Returns an error string if dimensions mismatch or any delta coefficient is non-finite.
pub fn reconstruct_style_delta(
    pca_basis: &[f32],
    delta_pred: &[f32],
    delta_zero: &[f32],
    d_p: usize,
) -> std::result::Result<Vec<f32>, &'static str> {
    let dim = STYLE_STAT_ROWS
        .checked_mul(d_p)
        .ok_or("style-stat dimension overflow")?;
    let k = delta_pred.len();
    if delta_zero.len() != k || pca_basis.len() != dim * k {
        return Err("safetensors tensor shape mismatch");
    }
    let mut delta_adj = vec![0.0_f32; k];
    for j in 0..k {
        let d = delta_pred[j] - delta_zero[j];
        if !d.is_finite() {
            return Err("non-finite delta coefficient");
        }
        delta_adj[j] = d;
    }
    let mut out = vec![0.0_f32; dim];
    for i in 0..dim {
        let row = &pca_basis[i * k..(i + 1) * k];
        let mut acc = 0.0_f32;
        for j in 0..k {
            acc += row[j] * delta_adj[j];
        }
        out[i] = acc;
    }
    Ok(out)
}

/// Applies bounded axis-aligned `[Δmean, Δlog_std]` steering onto a real voice
/// anchor while keeping each frame's L2 norm within `[norm_band_min, norm_band_max]`
/// of the anchor's original frame norm.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit pure-math parameters keep unit testing transparent"
)]
pub fn apply_style_delta_to_anchor(
    anchor_emb: &[f32],
    anchor_frames: usize,
    d_p: usize,
    anchor_mean: &[f64],
    d_mean: &[f32],
    d_log_std: &[f32],
    log_std_clamp: f32,
    norm_band_min: f32,
    norm_band_max: f32,
) -> std::result::Result<Vec<f32>, &'static str> {
    if anchor_emb.len() != anchor_frames * d_p
        || anchor_mean.len() != d_p
        || d_mean.len() != d_p
        || d_log_std.len() != d_p
    {
        return Err("anchor/style-delta shape mismatch");
    }
    let mut scales = Vec::with_capacity(d_p);
    for &dl in d_log_std {
        if !dl.is_finite() {
            return Err("non-finite delta log_std");
        }
        scales.push(dl.clamp(-log_std_clamp, log_std_clamp).exp());
    }

    let mut out = vec![0.0_f32; anchor_emb.len()];
    for t in 0..anchor_frames {
        let base = t * d_p;
        let src = &anchor_emb[base..base + d_p];
        let dst = &mut out[base..base + d_p];
        let mut orig_sq = 0.0_f64;
        let mut new_sq = 0.0_f64;
        for c in 0..d_p {
            let v = src[c];
            orig_sq += f64::from(v) * f64::from(v);
            let mu_c = anchor_mean[c] as f32;
            let steered = (v - mu_c) * scales[c] + mu_c + d_mean[c];
            if !steered.is_finite() {
                return Err("non-finite steered frame value");
            }
            dst[c] = steered;
            new_sq += f64::from(steered) * f64::from(steered);
        }
        let orig_norm = orig_sq.sqrt() as f32;
        let new_norm = new_sq.sqrt() as f32;
        if orig_norm > NORM_EPS && new_norm > NORM_EPS {
            let min_norm = orig_norm * norm_band_min;
            let max_norm = orig_norm * norm_band_max;
            let clamped_norm = new_norm.clamp(min_norm, max_norm);
            if (clamped_norm - new_norm).abs() > NORM_EPS {
                let ratio = clamped_norm / new_norm;
                for v in dst.iter_mut() {
                    *v *= ratio;
                }
            }
        }
    }
    Ok(out)
}

fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let t = st
        .tensor(name)
        .with_context(|| format!("Missing tensor '{name}' in MLP safetensors"))?;
    let vals: Vec<f32> = t
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    if !vals.iter().all(|v| v.is_finite()) {
        bail!("Tensor '{name}' contains NaN or Inf values");
    }
    Ok((vals, t.shape().to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstruct_exact_zero_when_delta_matches_zero() {
        let basis = vec![0.5, -0.5, 1.0, 2.0, -1.0, 0.0, 0.25, 0.75]; // [4, 2]
        let dz = vec![0.42_f32, -1.17];
        let out = reconstruct_style_delta(&basis, &dz, &dz, 2).expect("valid");
        assert_eq!(out, vec![0.0_f32; 4]);
    }

    #[test]
    fn style_delta_clamps_log_std_and_enforces_mimi_norm_shell() {
        let anchor = vec![3.0_f32, 0.0, 0.0, 3.0]; // 2 frames x 2 dims, each norm=3.0
        let mean = vec![1.5_f64, 1.5];
        let d_mean = vec![10.0_f32, -10.0]; // huge shift to trigger shell clamp
        let d_log_std = vec![5.0_f32, -5.0]; // extreme log_std to trigger [-0.35, 0.35] clamp
        let out = apply_style_delta_to_anchor(
            &anchor,
            2,
            2,
            &mean,
            &d_mean,
            &d_log_std,
            DEFAULT_LOG_STD_CLAMP,
            DEFAULT_NORM_BAND_MIN,
            DEFAULT_NORM_BAND_MAX,
        )
        .expect("valid");
        for t in 0..2 {
            let f = &out[t * 2..(t + 1) * 2];
            let norm = (f[0] * f[0] + f[1] * f[1]).sqrt();
            assert!(
                (3.0 * DEFAULT_NORM_BAND_MIN - 1e-4..=3.0 * DEFAULT_NORM_BAND_MAX + 1e-4)
                    .contains(&norm),
                "frame {t} norm {norm} drifted outside Mimi shell"
            );
        }
    }

    #[test]
    fn reconstruct_rejects_shape_mismatch_and_non_finite() {
        let basis = vec![0.0_f32; 8];
        let dz = vec![0.0_f32; 2];
        assert!(reconstruct_style_delta(&basis, &[f32::NAN, 0.0], &dz, 2).is_err());
        assert!(reconstruct_style_delta(&basis[..6], &[0.0, 0.0], &dz, 2).is_err());
    }

    #[test]
    fn mlp_zero_sliders_recover_real_anchor_identically() {
        let hidden = 4;
        let rank_k = 2;
        let d_p = 3;
        let in_proj = LinearLayer {
            in_dim: IN_DIM,
            out_dim: hidden,
            weight: vec![0.1_f32; hidden * IN_DIM],
            bias: vec![0.2, -0.3, 0.4, -0.1],
        };
        let block = ResPreLnBlock {
            norm: LayerNormLayer {
                dim: hidden,
                weight: vec![1.0_f32; hidden],
                bias: vec![0.0_f32; hidden],
            },
            fc1: LinearLayer {
                in_dim: hidden,
                out_dim: hidden,
                weight: vec![0.05_f32; hidden * hidden],
                bias: vec![0.1_f32; hidden],
            },
            fc2: LinearLayer {
                in_dim: hidden,
                out_dim: hidden,
                weight: vec![-0.05_f32; hidden * hidden],
                bias: vec![-0.2_f32; hidden],
            },
        };
        let out_norm = LayerNormLayer {
            dim: hidden,
            weight: vec![1.0_f32; hidden],
            bias: vec![0.0_f32; hidden],
        };
        let out_head = LinearLayer {
            in_dim: hidden,
            out_dim: rank_k,
            weight: vec![0.25_f32; rank_k * hidden],
            bias: vec![0.3, -0.4],
        };
        let mut mlp = EmotionDeltaMlp {
            in_proj,
            blocks: vec![block],
            out_norm,
            out_head,
            pca_basis: vec![0.2_f32; STYLE_STAT_ROWS * d_p * rank_k],
            delta_zero: vec![0.0_f32; rank_k],
            subspace: None,
            prompt_dim: d_p,
            steer_dim: d_p,
            rank_k,
            log_std_clamp: DEFAULT_LOG_STD_CLAMP,
            norm_band_min: DEFAULT_NORM_BAND_MIN,
            norm_band_max: DEFAULT_NORM_BAND_MAX,
        };
        mlp.delta_zero = mlp.raw_delta(&[0.0_f32; IN_DIM]).expect("zero delta");
        let anchor = vec![1.0_f32, 2.0, 2.0, -1.0, 2.0, 2.0];
        let mean = vec![0.0_f64, 2.0, 2.0];
        let out = mlp
            .steer_anchor(&[0_u8; IN_DIM], &anchor, 2, &mean)
            .expect("steer");
        assert_eq!(out, anchor);
    }
}
