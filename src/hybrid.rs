/*
######################################################
||                                                  ||
||  File:       hybrid.rs                           ||
||  Abstract:   SPEC-TTS-HYBRID-001 dual-mode core. ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Pure-Rust `SPEC-TTS-HYBRID-001` (Rev 1.1.0) Dual-Mode Emotion MLP Hybrid
//! runtime: model-parameterized Flow LM layer bounds (`100m`: 6 layers `0..=5`,
//! safe band `2..=4`, default `3`; `18m`: 8 layers `0..=7`, safe band `3..=5`,
//! default `4`), `HeadBMlp` hidden-state steering inference, L2 norm ceiling,
//! exact zero-anchor guarantee, and safe residual-stream hook application.

use std::path::Path;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use safetensors::SafeTensors;

use crate::config::IN_DIM;
use crate::config::ModelKind;

const LAYER_NORM_EPS: f32 = 1e-5;
const NORM_EPS: f32 = 1e-8;

pub const ALPHA_MIN: f32 = 0.0;
pub const ALPHA_NOMINAL: f32 = 0.45;
pub const ALPHA_MAX: f32 = 1.2;
pub const MOOD_NORM_MAX: f32 = 0.35;
pub const MAX_REL_NUDGE_RATIO: f32 = 0.15;
pub const ENVELOPE_HOLD_STEPS: usize = 12;
pub const ENVELOPE_DECAY_END_STEP: usize = 40;
pub const ENVELOPE_FLOOR: f32 = 0.35;

/// Verified Kyutai Pocket TTS architecture geometry and safe Flow LM hook band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelProfile {
    pub name: &'static str,
    pub d_p: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub hook_layer_min: usize,
    pub hook_layer_max: usize,
    pub hook_layer_default: usize,
}

/// Verified `100m` (`english_2026-04.yaml`) geometry: 6 layers (`0..=5`), safe band `2..=4`.
pub const MODEL_100M: ModelProfile = ModelProfile {
    name: "100m",
    d_p: 1024,
    d_model: 1024,
    num_heads: 16,
    num_layers: 6,
    hook_layer_min: 2,
    hook_layer_max: 4,
    hook_layer_default: 3,
};

/// Verified `18m-base` / `18m-refl` (`english_18m_refl_2026-10.yaml`) geometry: 8 layers (`0..=7`), safe band `3..=5`.
pub const MODEL_18M: ModelProfile = ModelProfile {
    name: "18m",
    d_p: 512,
    d_model: 512,
    num_heads: 8,
    num_layers: 8,
    hook_layer_min: 3,
    hook_layer_max: 5,
    hook_layer_default: 4,
};

impl ModelProfile {
    /// Returns the verified [`ModelProfile`] for a [`ModelKind`].
    pub const fn for_kind(kind: ModelKind) -> Self {
        match kind {
            ModelKind::Full100M | ModelKind::V2100M | ModelKind::Rl100M => MODEL_100M,
            ModelKind::Base18M | ModelKind::Refl18M => MODEL_18M,
        }
    }

    /// Validates that `layer_idx` falls inside the safe middle hook band for this model.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer_idx` is outside `[hook_layer_min, hook_layer_max]`
    /// or `>= num_layers`.
    pub fn validate_hook_layer(&self, layer_idx: usize) -> Result<()> {
        if layer_idx < self.hook_layer_min
            || layer_idx > self.hook_layer_max
            || layer_idx >= self.num_layers
        {
            bail!(
                "Hook layer {layer_idx} is out of bounds for {} (num_layers={}, safe band {}..={})",
                self.name,
                self.num_layers,
                self.hook_layer_min,
                self.hook_layer_max
            );
        }
        Ok(())
    }
}

/// Operating mode for the `SPEC-TTS-HYBRID-001` Dual-Mode Emotion MLP Hybrid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HybridMode {
    /// Prompt-side steering only (Head A / geometric seed); zero Flow LM layer hooks.
    #[default]
    SeedOnly,
    /// Fixed neutral voice prompt + Head B middle-layer Flow LM hook.
    NudgeOnly,
    /// Full dual-mode: prompt-side seed + Head B middle-layer Flow LM hook.
    DualHybrid,
}

impl HybridMode {
    /// Parses a CLI `--hybrid-mode` value (`seed-only`, `nudge-only`, or `dual-hybrid`).
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a known hybrid operating mode.
    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "seed-only" | "seed_only" | "seed" => Ok(Self::SeedOnly),
            "nudge-only" | "nudge_only" | "nudge" => Ok(Self::NudgeOnly),
            "dual-hybrid" | "dual_hybrid" | "dual" | "hybrid" => Ok(Self::DualHybrid),
            other => bail!(
                "Unknown --hybrid-mode '{other}'. Expected one of: \
                 seed-only (default), nudge-only, dual-hybrid"
            ),
        }
    }

    /// Returns the canonical CLI label for logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SeedOnly => "seed-only",
            Self::NudgeOnly => "nudge-only",
            Self::DualHybrid => "dual-hybrid",
        }
    }

    /// Returns `true` when Head B Flow LM hidden-state steering is active.
    pub const fn uses_head_b(self) -> bool {
        matches!(self, Self::NudgeOnly | Self::DualHybrid)
    }
}

pub const BURES_MIX_MIN: f32 = 0.0;
pub const BURES_MIX_MAX: f32 = 1.0;
pub const BURES_MIX_DEFAULT: f32 = 1.0;

/// Validated runtime configuration for `SPEC-TTS-HYBRID-001` inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridRuntimeConfig {
    pub mode: HybridMode,
    pub alpha: f32,
    pub hook_layer: usize,
    pub gamma: f32,
    /// Damping factor (`0.0..=1.0`) pulling `dual-hybrid` prompt steering back
    /// toward `neutral_mid` via Bures transport while keeping Head B unscaled.
    /// `1.0` preserves legacy behavior; `0.0` matches `nudge-only` prompt lock.
    pub bures_mix: f32,
}

impl HybridRuntimeConfig {
    /// Builds and validates a [`HybridRuntimeConfig`] for `profile`.
    ///
    /// # Errors
    ///
    /// Returns an error if `alpha` is outside `[0.0, 1.2]`, `gamma` is non-finite
    /// or negative, or `hook_layer` falls outside the model's safe middle band.
    pub fn build(
        profile: &ModelProfile,
        mode: HybridMode,
        alpha: f32,
        hook_layer: Option<usize>,
    ) -> Result<Self> {
        if !alpha.is_finite() || !(ALPHA_MIN..=ALPHA_MAX).contains(&alpha) {
            bail!("--hybrid-alpha {alpha} is outside safe bounds [{ALPHA_MIN:.1}, {ALPHA_MAX:.1}]");
        }
        let resolved_layer = hook_layer.unwrap_or(profile.hook_layer_default);
        profile.validate_hook_layer(resolved_layer)?;
        Ok(Self {
            mode,
            alpha,
            hook_layer: resolved_layer,
            gamma: 1.0,
            bures_mix: BURES_MIX_DEFAULT,
        })
    }

    /// Validates and sets `bures_mix` (`0.0..=1.0`) on this configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if `bures_mix` is non-finite or outside `[0.0, 1.0]`.
    pub fn with_bures_mix(mut self, bures_mix: f32) -> Result<Self> {
        if !bures_mix.is_finite() || !(BURES_MIX_MIN..=BURES_MIX_MAX).contains(&bures_mix) {
            bail!(
                "--bures-mix {bures_mix} is outside safe bounds \
                 [{BURES_MIX_MIN:.1}, {BURES_MIX_MAX:.1}]"
            );
        }
        self.bures_mix = bures_mix;
        Ok(self)
    }
}

/// Active per-utterance hidden-state nudge passed into `synthesize_from_tensor`.
pub struct ActiveHiddenNudge<'a> {
    pub mood_vec: &'a [f32],
    pub alpha: f32,
    pub gamma_l: f32,
    pub layer_idx: usize,
    pub profile: ModelProfile,
}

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
            bail!("Invalid Head B linear shapes for '{prefix}': W={w_shape:?}, b={b_shape:?}");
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
            bail!(
                "Head B linear input len {} != expected {}",
                x.len(),
                self.in_dim
            );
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
            bail!("Invalid Head B LayerNorm shapes for '{prefix}': W={w_shape:?}, b={b_shape:?}");
        }
        Ok(Self {
            dim: w_shape[0],
            weight,
            bias,
        })
    }

    fn forward(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.dim {
            bail!(
                "Head B LayerNorm input len {} != expected {}",
                x.len(),
                self.dim
            );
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

/// Loaded `SPEC-TTS-HYBRID-001` Head B Core-Nudge MLP (`11 -> 128 -> d_model`).
///
/// Operates strictly in transformer hidden-state space (`d_model`), anchored
/// with `mood_zero = f_B(0)` and L2-clamped to `<= MOOD_NORM_MAX`.
pub struct HeadBMlp {
    in_proj: LinearLayer,
    norm: LayerNormLayer,
    out_proj: LinearLayer,
    mood_zero: Vec<f32>,
    hook_layer: Option<usize>,
    d_model: usize,
    norm_max: f32,
}

impl HeadBMlp {
    /// Loads and validates a `<profile>_hybrid_<model>.safetensors` Head B checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, contains non-finite values,
    /// or mismatches `profile.d_model` or `IN_DIM`.
    pub fn load(path: &Path, profile: &ModelProfile) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read Head B checkpoint '{}'", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("Invalid safetensors archive '{}'", path.display()))?;

        let in_proj = LinearLayer::from_tensors(&st, "head_b.in_proj")?;
        if in_proj.in_dim != IN_DIM {
            bail!(
                "Head B '{}' expects {} emotion axes, but repo IN_DIM={IN_DIM}",
                path.display(),
                in_proj.in_dim
            );
        }
        let hidden_dim = in_proj.out_dim;
        let norm = LayerNormLayer::from_tensors(&st, "head_b.norm")?;
        let out_proj = LinearLayer::from_tensors(&st, "head_b.out_proj")?;
        if norm.dim != hidden_dim || out_proj.in_dim != hidden_dim {
            bail!("Head B hidden dimension mismatch against hidden_dim={hidden_dim}");
        }
        if out_proj.out_dim != profile.d_model {
            bail!(
                "Head B '{}' outputs {} dims, expected d_model={} for {}",
                path.display(),
                out_proj.out_dim,
                profile.d_model,
                profile.name
            );
        }
        let (mood_zero, mz_shape) = read_f32_tensor(&st, "head_b.mood_zero")?;
        if mz_shape != [profile.d_model] {
            bail!(
                "head_b.mood_zero shape {mz_shape:?} != expected [{}]",
                profile.d_model
            );
        }

        let mut hook_layer = None;
        if let Ok(t) = st.tensor("head_b.hook_layer")
            && let Some(first) = t.data().as_chunks::<8>().0.first()
        {
            let layer = i64::from_le_bytes(*first) as usize;
            profile.validate_hook_layer(layer)?;
            hook_layer = Some(layer);
        }

        let norm_max = if let Ok((vals, _)) = read_f32_tensor(&st, "head_b.mood_norm_max") {
            vals.first().copied().unwrap_or(MOOD_NORM_MAX)
        } else {
            MOOD_NORM_MAX
        };
        if !norm_max.is_finite() || norm_max <= 0.0 || norm_max > 32.0 {
            bail!("Invalid head_b.mood_norm_max={norm_max} (expected in (0.0, 32.0])");
        }

        Ok(Self {
            in_proj,
            norm,
            out_proj,
            mood_zero,
            hook_layer,
            d_model: profile.d_model,
            norm_max,
        })
    }

    /// Returns the Flow LM layer index this checkpoint was trained against, if recorded.
    pub const fn hook_layer(&self) -> Option<usize> {
        self.hook_layer
    }

    /// Runs the unanchored forward pass `f_B(x)` for normalized inputs `x` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns an error if any input or output value is non-finite.
    pub fn raw_forward(&self, x: &[f32; IN_DIM]) -> Result<Vec<f32>> {
        if !x.iter().all(|v| v.is_finite()) {
            bail!("Normalized emotion vector contains NaN or Inf");
        }
        let h = self.in_proj.forward(x)?;
        let mut normed = self.norm.forward(&h)?;
        for v in &mut normed {
            *v = silu(*v);
        }
        let out = self.out_proj.forward(&normed)?;
        if !out.iter().all(|v| v.is_finite()) {
            bail!("Head B forward pass produced non-finite values");
        }
        Ok(out)
    }

    /// Predicts the anchored, L2-norm-clamped hidden-state `mood_vec[d_model]`
    /// from raw `0..=255` emotion sliders.
    ///
    /// Guarantees an exact zero vector when all sliders are `0`.
    ///
    /// # Errors
    ///
    /// Returns an error if forward inference produces non-finite values.
    pub fn predict_mood_vec(&self, sliders: &[u8; IN_DIM]) -> Result<Vec<f32>> {
        if sliders[1..].iter().all(|&u| u == 0) {
            return Ok(vec![0.0_f32; self.d_model]);
        }
        let mut x = [0.0_f32; IN_DIM];
        for (dst, &u) in x.iter_mut().zip(sliders) {
            *dst = f32::from(u) / 255.0_f32;
        }
        let raw = self.raw_forward(&x)?;
        let mut mood = Vec::with_capacity(self.d_model);
        let mut norm_sq = 0.0_f64;
        for (&r, &z) in raw.iter().zip(&self.mood_zero) {
            let d = r - z;
            norm_sq += f64::from(d) * f64::from(d);
            mood.push(d);
        }
        let norm = norm_sq.sqrt() as f32;
        if norm > NORM_EPS {
            let target_norm = self.norm_max * (norm / self.norm_max).tanh();
            let scale = target_norm / (norm + NORM_EPS);
            for v in &mut mood {
                *v *= scale;
            }
        }
        Ok(mood)
    }
}

/// Computes an ADSR-style per-frame attenuation envelope for Head B steering.
///
/// Holds full `1.0` strength during the initial attack window (`0..12` frames,
/// ~0.96 s at 12.5 Hz) to establish emotional prosody cleanly, then tapers via
/// a smooth half-cosine down to `ENVELOPE_FLOOR` (`0.35`) by frame 40 (~3.2 s)
/// so long utterances never snowball into acoustic drift or breathiness.
pub fn step_envelope(step: usize) -> f32 {
    if step < ENVELOPE_HOLD_STEPS {
        1.0
    } else if step >= ENVELOPE_DECAY_END_STEP {
        ENVELOPE_FLOOR
    } else {
        let t = (step - ENVELOPE_HOLD_STEPS) as f32
            / (ENVELOPE_DECAY_END_STEP - ENVELOPE_HOLD_STEPS) as f32;
        let cos_blend = 0.5_f32 * (1.0_f32 + (std::f32::consts::PI * t).cos());
        ENVELOPE_FLOOR + (1.0_f32 - ENVELOPE_FLOOR) * cos_blend
    }
}

/// Applies an exact 2D plane rotation `h_l <- ||h_l|| * (cos(theta) * u_h + sin(theta) * u_perp)`
/// in the `(u_h, u_perp)` plane spanned by each token's hidden state and the component
/// of `mood_vec` orthogonal to it, capping `tan(theta)` at `MAX_REL_NUDGE_RATIO` (15%)
/// of each token's live L2 norm `||h_l||`.
///
/// # Errors
///
/// Returns an error if `alpha` is outside `[0.0, 1.2]`, `layer_idx` is outside
/// the model's safe middle band, `h_l` is not a multiple of `profile.d_model`,
/// `mood_vec.len() != profile.d_model`, or any value is non-finite.
pub fn apply_hidden_hook(
    h_l: &mut [f32],
    mood_vec: &[f32],
    alpha: f32,
    gamma_l: f32,
    layer_idx: usize,
    profile: &ModelProfile,
) -> Result<()> {
    if !alpha.is_finite() || !(ALPHA_MIN..=ALPHA_MAX).contains(&alpha) {
        bail!("alpha {alpha} outside safe bounds [{ALPHA_MIN:.1}, {ALPHA_MAX:.1}]");
    }
    if !gamma_l.is_finite() || gamma_l < 0.0 {
        bail!("gamma_l {gamma_l} must be a finite non-negative float");
    }
    profile.validate_hook_layer(layer_idx)?;
    if mood_vec.len() != profile.d_model {
        bail!(
            "mood_vec len {} != model d_model {}",
            mood_vec.len(),
            profile.d_model
        );
    }
    if h_l.is_empty() || !h_l.len().is_multiple_of(profile.d_model) {
        bail!(
            "hidden state buffer len {} is not a positive multiple of d_model {}",
            h_l.len(),
            profile.d_model
        );
    }
    if !mood_vec.iter().all(|v| v.is_finite()) {
        bail!("mood_vec contains non-finite values");
    }

    let gain = f64::from(alpha) * f64::from(gamma_l);
    let mood_norm = mood_vec
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if gain == 0.0 || mood_norm <= f64::from(NORM_EPS) {
        return Ok(());
    }
    for token_slice in h_l.chunks_exact_mut(profile.d_model) {
        let h_norm = token_slice
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if h_norm <= f64::from(NORM_EPS) {
            continue;
        }
        let inv_h = 1.0_f64 / h_norm;
        let dot_hm: f64 = token_slice
            .iter()
            .zip(mood_vec)
            .map(|(&h, &m)| f64::from(h) * f64::from(m))
            .sum();
        let m_par = dot_hm * inv_h;
        let m_perp_norm = token_slice
            .iter()
            .zip(mood_vec)
            .map(|(&h, &m)| {
                let d = f64::from(m) - m_par * (f64::from(h) * inv_h);
                d * d
            })
            .sum::<f64>()
            .sqrt();
        if m_perp_norm <= f64::from(NORM_EPS) {
            continue;
        }
        let max_step = h_norm * f64::from(MAX_REL_NUDGE_RATIO);
        let eff_step = (gain * m_perp_norm).min(max_step);
        let theta = (eff_step * inv_h).atan();
        let (sin_t, cos_t) = theta.sin_cos();
        let inv_perp = 1.0_f64 / m_perp_norm;

        for (h, &m) in token_slice.iter_mut().zip(mood_vec) {
            let u_h = f64::from(*h) * inv_h;
            let u_perp = (f64::from(m) - m_par * u_h) * inv_perp;
            *h = (h_norm * (cos_t * u_h + sin_t * u_perp)) as f32;
        }
    }
    Ok(())
}

fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let t = st
        .tensor(name)
        .with_context(|| format!("Missing tensor '{name}' in Head B safetensors"))?;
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

    fn synthetic_head_b(d_model: usize, out_scale: f32) -> HeadBMlp {
        let hidden = 8;
        let in_proj = LinearLayer {
            in_dim: IN_DIM,
            out_dim: hidden,
            weight: vec![0.25_f32; hidden * IN_DIM],
            bias: vec![0.1_f32; hidden],
        };
        let norm = LayerNormLayer {
            dim: hidden,
            weight: vec![1.0_f32; hidden],
            bias: vec![0.0_f32; hidden],
        };
        let out_proj = LinearLayer {
            in_dim: hidden,
            out_dim: d_model,
            weight: vec![out_scale; d_model * hidden],
            bias: vec![0.05_f32; d_model],
        };
        let mut head = HeadBMlp {
            in_proj,
            norm,
            out_proj,
            mood_zero: vec![0.0_f32; d_model],
            hook_layer: Some(MODEL_18M.hook_layer_default),
            d_model,
            norm_max: MOOD_NORM_MAX,
        };
        head.mood_zero = head.raw_forward(&[0.0_f32; IN_DIM]).expect("zero forward");
        head
    }

    #[test]
    fn model_100m_enforces_six_layer_bounds() {
        assert!(MODEL_100M.validate_hook_layer(1).is_err());
        assert!(MODEL_100M.validate_hook_layer(2).is_ok());
        assert!(MODEL_100M.validate_hook_layer(3).is_ok());
        assert!(MODEL_100M.validate_hook_layer(4).is_ok());
        assert!(MODEL_100M.validate_hook_layer(5).is_err());
        assert!(MODEL_100M.validate_hook_layer(6).is_err());
    }

    #[test]
    fn model_18m_enforces_eight_layer_bounds() {
        assert!(MODEL_18M.validate_hook_layer(2).is_err());
        assert!(MODEL_18M.validate_hook_layer(3).is_ok());
        assert!(MODEL_18M.validate_hook_layer(4).is_ok());
        assert!(MODEL_18M.validate_hook_layer(5).is_ok());
        assert!(MODEL_18M.validate_hook_layer(6).is_err());
        assert!(MODEL_18M.validate_hook_layer(8).is_err());
    }

    #[test]
    fn apply_hidden_hook_validates_bounds_and_preserves_norm_with_relative_cap() {
        let mut h = vec![0.0_f32; MODEL_100M.d_model];
        h[0] = 2.0_f32;
        let orig_norm = 2.0_f32;
        let mut mood = vec![0.0_f32; MODEL_100M.d_model];
        mood[1] = 10.0_f32; // huge orthogonal nudge -> capped at 15% of ||h|| = 0.30

        apply_hidden_hook(&mut h, &mood, 1.0, 1.0, 3, &MODEL_100M).expect("valid hook");
        let new_norm = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (new_norm - orig_norm).abs() < 1e-5,
            "norm should be preserved: orig={orig_norm}, new={new_norm}"
        );
        // Orthogonal component rotated cleanly toward mood[1], bounded by 15% relative step
        assert!(
            (0.25..=0.31).contains(&h[1]),
            "unexpected rotated h[1]={}",
            h[1]
        );

        assert!(apply_hidden_hook(&mut h, &mood, 1.25, 1.0, 3, &MODEL_100M).is_err());
        assert!(apply_hidden_hook(&mut h, &mood, -0.1, 1.0, 3, &MODEL_100M).is_err());
        assert!(apply_hidden_hook(&mut h, &mood, 0.8, 1.0, 5, &MODEL_100M).is_err());
        assert!(apply_hidden_hook(&mut h, &mood[..16], 0.8, 1.0, 3, &MODEL_100M).is_err());
    }

    #[test]
    fn head_b_zero_and_pure_neutral_sliders_recover_exact_zero_mood_vec() {
        let head = synthetic_head_b(MODEL_100M.d_model, 0.2);
        let mood_zero = head.predict_mood_vec(&[0u8; IN_DIM]).expect("predict");
        assert_eq!(
            mood_zero.iter().map(|v| v.abs()).fold(0.0_f32, f32::max),
            0.0_f32
        );

        let mut pure_neutral = [0u8; IN_DIM];
        pure_neutral[0] = 128;
        let mood_neutral = head.predict_mood_vec(&pure_neutral).expect("predict");
        assert_eq!(
            mood_neutral.iter().map(|v| v.abs()).fold(0.0_f32, f32::max),
            0.0_f32
        );
    }

    #[test]
    fn head_b_clamps_mood_norm_to_ceiling() {
        let head = synthetic_head_b(MODEL_18M.d_model, 5.0);
        let sliders = [255u8; IN_DIM];
        let mood = head.predict_mood_vec(&sliders).expect("predict");
        let norm = mood.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm <= MOOD_NORM_MAX + 1e-5,
            "norm {norm} exceeded ceiling {MOOD_NORM_MAX}"
        );
    }

    #[test]
    fn step_envelope_holds_tapers_and_floors() {
        assert!((step_envelope(0) - 1.0).abs() < 1e-6);
        assert!((step_envelope(ENVELOPE_HOLD_STEPS - 1) - 1.0).abs() < 1e-6);
        let mid = step_envelope((ENVELOPE_HOLD_STEPS + ENVELOPE_DECAY_END_STEP) / 2);
        assert!((ENVELOPE_FLOOR..1.0).contains(&mid));
        assert!((step_envelope(ENVELOPE_DECAY_END_STEP) - ENVELOPE_FLOOR).abs() < 1e-6);
        assert!((step_envelope(120) - ENVELOPE_FLOOR).abs() < 1e-6);
    }

    #[test]
    fn exact_plane_rotation_ignores_parallel_component_and_preserves_norm() {
        let mut h = vec![0.0_f32; MODEL_100M.d_model];
        h[0] = 2.0_f32;
        let mut mood = vec![0.0_f32; MODEL_100M.d_model];
        mood[0] = -5.0_f32; // strong opposing parallel component
        mood[1] = 0.2_f32; // small orthogonal component

        apply_hidden_hook(&mut h, &mood, 1.0, 1.0, 3, &MODEL_100M).expect("valid hook");
        let new_norm = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((new_norm - 2.0).abs() < 1e-5);
        assert!(
            h[0] > 1.9,
            "parallel component must not flip h[0]: {}",
            h[0]
        );
        assert!((0.19..0.21).contains(&h[1]), "unexpected h[1]={}", h[1]);
    }
}
