/*
######################################################
||                                                  ||
||  File:       assets.rs                           ||
||  Abstract:   HF asset loading, tokenizer, RNG.   ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Hugging Face model download, weight loading, SentencePiece tokenizer adapter,
//! and temperature-scaled noise RNG for Pocket TTS.

use std::collections::HashMap;
use std::path::Path;
use std::path::PathBuf;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use ptts::tts_model::MimiEnc;
use ptts::tts_model::TTSModel;
use rand::RngCore;
use rand::SeedableRng as _;
use rand_distr::Distribution as _;
use rand_distr::StandardNormal;
use xn::quantized::Q80F32;

use crate::config::MODEL_REPO;
use crate::config::ModelSpec;
use crate::config::TOK_REPO;

/// Unquantized `f32` CPU execution backend for maximum clone fidelity.
pub type CpuF32 = xn::Unquantized<f32, xn::CpuDevice>;

/// Block-quantized `q8_0` CPU execution backend for lower RAM and faster chat.
pub type CpuQ80 = Q80F32;

/// Runtime weight precision (`--quant f32|q80`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantMode {
    F32,
    Q80,
}

impl QuantMode {
    /// Parses a CLI `--quant` flag value (`f32` or `q80`).
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a supported precision mode.
    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "none" => Ok(Self::F32),
            "q80" | "q8_0" | "q8" => Ok(Self::Q80),
            other => bail!("Unknown --quant '{other}'. Expected one of: f32, q80"),
        }
    }

    /// Returns the canonical lowercase label for logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q80 => "q80",
        }
    }
}

/// Default deterministic RNG seed for synthesis (`--seed 42` or `--seed random`).
pub const DEFAULT_RNG_SEED: u64 = 42;

/// Default per-axis Gaussian tail cutoff (`0.0` disables per-axis rejection
/// sampling so the 32-D noise distribution stays rotation-invariant with zero
/// hypercube corner bias; pass `--noise-clamp 2.5` to re-enable).
pub const DEFAULT_NOISE_CLAMP: f32 = 0.0;

/// Default isotropic 32-D spherical L2 norm ceiling per Flow LM noise frame
/// (`E[||z||] ≈ 5.61`, `std ≈ 0.70`; `7.2` touches `1.47%` of frames with only
/// `0.22%` per-axis variance cut; `0.0` disables spherical norm truncation).
pub const DEFAULT_SPHERICAL_MAX_NORM: f32 = 7.2;

/// Pocket TTS latent noise dimension drawn per 80 ms Flow LM decode step.
pub const LATENT_NOISE_DIM: usize = 32;

const MAX_REJECTION_ITERS: usize = 16;

/// Selectable Flow LM noise PRNG backend (`--rng pcg32|legacy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RngBackend {
    /// Fast PCG32 (XSH-RR 64/32) driving `rand_distr::StandardNormal` Ziggurat (default).
    #[default]
    Pcg32,
    /// Legacy `rand::rngs::StdRng` (ChaCha12) driving `rand_distr::StandardNormal` Ziggurat.
    Legacy,
}

impl RngBackend {
    /// Parses a CLI `--rng` flag value (`pcg32` or `legacy`).
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a known RNG backend.
    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcg32" | "pcg" | "fast" => Ok(Self::Pcg32),
            "legacy" | "std" | "stdrng" | "chacha" => Ok(Self::Legacy),
            other => bail!("Unknown --rng '{other}'. Expected one of: pcg32 (default), legacy"),
        }
    }
}

/// Explicit, thread-safe Flow LM noise configuration passed by value into
/// synthesis calls (eliminates process-wide mutable RNG globals).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RngConfig {
    pub backend: RngBackend,
    pub seed: u64,
    pub noise_clamp: f32,
    pub spherical_max_norm: f32,
}

impl Default for RngConfig {
    fn default() -> Self {
        Self {
            backend: RngBackend::default(),
            seed: DEFAULT_RNG_SEED,
            noise_clamp: DEFAULT_NOISE_CLAMP,
            spherical_max_norm: DEFAULT_SPHERICAL_MAX_NORM,
        }
    }
}

/// Wrapper implementing `ptts::Tokenizer` over `sentencepiece::SentencePieceProcessor`.
pub struct SpTokenizer(sentencepiece::SentencePieceProcessor);

impl SpTokenizer {
    /// Opens a SentencePiece model file from disk.
    ///
    /// # Errors
    ///
    /// Returns an error if the model file cannot be opened or parsed.
    pub fn open(path: &Path) -> Result<Self> {
        let proc = sentencepiece::SentencePieceProcessor::open(path).with_context(|| {
            format!("Failed to open SentencePiece tokenizer {}", path.display())
        })?;
        Ok(Self(proc))
    }
}

impl ptts::Tokenizer for SpTokenizer {
    fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
        self.0
            .encode(text)
            .map(|pieces| pieces.into_iter().map(|p| p.id).collect())
            .map_err(|e| xn::Error::msg(format!("{e}")))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        self.0
            .decode_piece_ids(tokens)
            .map_err(|e| xn::Error::msg(format!("{e}")))
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Fast deterministic PCG32 (XSH-RR 64/32) generator seeded via SplitMix64.
pub(crate) struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    pub(crate) fn with_seed(seed: u64) -> Self {
        let mut sm = SplitMix64(seed);
        let init_state = sm.next();
        let init_seq = sm.next();
        let mut rng = Self {
            state: 0,
            inc: (init_seq << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(init_state);
        rng.next_u32();
        rng
    }

    /// Returns a uniform float in `[0.0, 1.0)` with 24-bit mantissa precision.
    pub(crate) fn next_unit_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

impl RngCore for Pcg32 {
    fn next_u32(&mut self) -> u32 {
        let old_state = self.state;
        self.state = old_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
        let rot = (old_state >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    fn next_u64(&mut self) -> u64 {
        (u64::from(self.next_u32()) << 32) | u64::from(self.next_u32())
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(4) {
            let bytes = self.next_u32().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

enum NoiseEngine {
    Pcg32(Pcg32),
    Legacy(Box<rand::rngs::StdRng>),
}

/// Deterministic Ziggurat Gaussian noise generator scaled by `sqrt(temperature)`
/// with bounded rejection sampling and optional 32-D spherical norm truncation.
pub struct CpuNoiseRng {
    engine: NoiseEngine,
    temperature: f32,
    noise_clamp: f32,
    spherical_max_norm: f32,
    frame_buf: [f32; LATENT_NOISE_DIM],
    frame_idx: usize,
}

impl CpuNoiseRng {
    /// Creates a seeded noise generator from an explicit [`RngConfig`].
    pub fn new(seed: u64, temperature: f32, cfg: RngConfig) -> Self {
        let engine = match cfg.backend {
            RngBackend::Pcg32 => NoiseEngine::Pcg32(Pcg32::with_seed(seed)),
            RngBackend::Legacy => {
                NoiseEngine::Legacy(Box::new(rand::rngs::StdRng::seed_from_u64(seed)))
            }
        };
        Self {
            engine,
            temperature,
            noise_clamp: cfg.noise_clamp.max(0.0),
            spherical_max_norm: cfg.spherical_max_norm.max(0.0),
            frame_buf: [0.0; LATENT_NOISE_DIM],
            frame_idx: LATENT_NOISE_DIM,
        }
    }

    /// Updates the sampling temperature in place (e.g. onset ramp or post-EOS mute).
    pub fn set_temperature(&mut self, temperature: f32) {
        self.temperature = temperature;
    }

    fn next_standard_normal(&mut self) -> f32 {
        match &mut self.engine {
            NoiseEngine::Pcg32(rng) => StandardNormal.sample(rng),
            NoiseEngine::Legacy(rng) => StandardNormal.sample(rng.as_mut()),
        }
    }

    fn next_truncated_normal(&mut self) -> f32 {
        if self.noise_clamp <= 0.0 {
            return self.next_standard_normal();
        }
        for _ in 0..MAX_REJECTION_ITERS {
            let z = self.next_standard_normal();
            if z.abs() <= self.noise_clamp {
                return z;
            }
        }
        self.next_standard_normal()
            .clamp(-self.noise_clamp, self.noise_clamp)
    }

    fn refill_spherical_frame(&mut self) {
        let mut sum_sq = 0.0_f64;
        for i in 0..LATENT_NOISE_DIM {
            let z = self.next_truncated_normal();
            self.frame_buf[i] = z;
            sum_sq += f64::from(z) * f64::from(z);
        }
        let norm = sum_sq.sqrt() as f32;
        if norm > self.spherical_max_norm && norm > 0.0 {
            let rescale = self.spherical_max_norm / norm;
            for slot in &mut self.frame_buf {
                *slot *= rescale;
            }
        }
        self.frame_idx = 0;
    }
}

impl ptts::flow_lm::Rng for CpuNoiseRng {
    fn sample(&mut self) -> f32 {
        let scale = self.temperature.max(0.0).sqrt();
        if scale == 0.0 {
            return 0.0;
        }
        let z = if self.spherical_max_norm > 0.0 {
            if self.frame_idx >= LATENT_NOISE_DIM {
                self.refill_spherical_frame();
            }
            let val = self.frame_buf[self.frame_idx];
            self.frame_idx += 1;
            val
        } else {
            self.next_truncated_normal()
        };
        z * scale
    }
}

/// Downloads or resolves cached model weights and tokenizer paths from Hugging Face.
///
/// # Errors
///
/// Returns an error if Hugging Face authentication or file retrieval fails.
pub fn fetch_cached_assets(spec: &ModelSpec) -> Result<(PathBuf, PathBuf)> {
    let fallback_token = if std::env::var_os("HF_TOKEN").is_none() {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(|home| {
                PathBuf::from(home)
                    .join(".cache")
                    .join("huggingface")
                    .join("token")
            })
            .and_then(|tok_file| std::fs::read_to_string(tok_file).ok())
            .map(|tok| tok.trim().to_string())
            .filter(|clean| !clean.is_empty())
    } else {
        None
    };

    let client = match fallback_token {
        Some(token) => hf_hub::HFClientBuilder::new().token(token).build_sync()?,
        None => hf_hub::HFClientSync::new()?,
    };
    let (owner, name) = hf_hub::split_id(MODEL_REPO);
    let model_path = client
        .model(owner, name)
        .download_file()
        .filename(spec.model_file)
        .revision(spec.model_rev.to_string())
        .send()
        .with_context(|| {
            format!(
                "Could not download {} for {} (ensure HF_TOKEN is valid for {MODEL_REPO})",
                spec.model_file, spec.label
            )
        })?;

    let (t_owner, t_name) = hf_hub::split_id(TOK_REPO);
    let tok_path = client
        .model(t_owner, t_name)
        .download_file()
        .filename(spec.tok_file)
        .revision(spec.tok_rev.to_string())
        .send()
        .with_context(|| format!("Could not download {}", spec.tok_file))?;

    Ok((model_path, tok_path))
}

/// Loads safetensor weights onto the CPU device with Pocket TTS key remapping.
///
/// # Errors
///
/// Returns an error if the weights file cannot be opened or mapped.
pub fn load_vb(weights_path: &Path) -> Result<xn::nn::Path<xn::CpuDevice>> {
    let vb = xn::nn::VB::load_with_key_map(&[weights_path.to_path_buf()], xn::CPU, |name| {
        let mapped = ptts::loader::remap_key(name)?;
        if mapped == "flow_lm.bos_before_voice" {
            Some("flow_lm.condition_provider.conditioners.speaker_wavs.sink".to_string())
        } else {
            Some(mapped)
        }
    })?;
    Ok(vb.root())
}

/// Loads `flow_lm.speaker_proj_weight` (`[emb_dim, latent_dim]`) as contiguous
/// row-major `f32` values for exact pre-projection subspace steering.
///
/// # Errors
///
/// Returns an error if the tensor is missing, has an unexpected shape, or
/// contains non-finite values.
pub fn load_speaker_proj_weight(
    vb: &xn::nn::Path<xn::CpuDevice>,
    spec: &ModelSpec,
) -> Result<Vec<f32>> {
    let latent_dim = spec.latent_dim();
    let tensor: xn::Tensor<f32, xn::CpuDevice> = vb
        .tensor(
            ptts::loader::SPEAKER_PROJ_WEIGHT,
            (spec.emb_dim, latent_dim),
        )
        .with_context(|| {
            format!(
                "Failed to load '{}' [{}, {}] for {}",
                ptts::loader::SPEAKER_PROJ_WEIGHT,
                spec.emb_dim,
                latent_dim,
                spec.label
            )
        })?;
    let vals = tensor.to_vec()?;
    let expected = spec.emb_dim * latent_dim;
    if vals.len() != expected {
        bail!(
            "Loaded speaker_proj_weight len {} != expected {expected}",
            vals.len()
        );
    }
    if !vals.iter().all(|v| v.is_finite()) {
        bail!("Loaded speaker_proj_weight contains NaN or Inf values");
    }
    Ok(vals)
}

/// Loads `TTSModel<Q>` with its internal SentencePiece tokenizer, skipping `MimiEnc` weights.
///
/// # Errors
///
/// Returns an error if asset download, weight loading, or tokenizer loading fails.
pub fn load_tts_only<Q: xn::BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
) -> Result<TTSModel<Q>> {
    let (weights_path, tok_path) = fetch_cached_assets(spec)?;
    let vb = load_vb(&weights_path)?;
    let cfg = spec.build_config()?;
    let sp_model = SpTokenizer::open(&tok_path)?;
    let model = TTSModel::<Q>::load(&vb, Box::new(sp_model), &cfg, &HashMap::new())?;
    Ok(model)
}

/// Loads `TTSModel<Q>` (with internal tokenizer) and `MimiEnc<Q>` (used by `speak-raw` and `extract-hidden`).
///
/// # Errors
///
/// Returns an error if asset download, model loading, or encoder loading fails.
pub fn load_tts_and_encoder<Q: xn::BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
) -> Result<(TTSModel<Q>, MimiEnc<Q>)> {
    let (weights_path, tok_path) = fetch_cached_assets(spec)?;
    let vb = load_vb(&weights_path)?;
    let cfg = spec.build_config()?;
    let sp_model = SpTokenizer::open(&tok_path)?;
    let model = TTSModel::<Q>::load(&vb, Box::new(sp_model), &cfg, &HashMap::new())?;
    let encoder = MimiEnc::<Q>::load(&vb, &cfg)?;
    Ok((model, encoder))
}

#[cfg(test)]
mod tests {
    use ptts::flow_lm::Rng;

    use super::*;

    #[test]
    fn pcg32_and_legacy_ziggurat_rngs_are_deterministic_bounded_and_mutable_to_zero() {
        let temp = 0.64_f32;
        let scale = temp.sqrt();
        let norm_limit = DEFAULT_SPHERICAL_MAX_NORM * scale + 1e-4;
        for backend in [RngBackend::Pcg32, RngBackend::Legacy] {
            let cfg = RngConfig {
                backend,
                ..RngConfig::default()
            };
            let mut a = CpuNoiseRng::new(42, temp, cfg);
            let mut b = CpuNoiseRng::new(42, temp, cfg);
            for _frame in 0..16 {
                let mut sum_sq = 0.0_f64;
                for _ in 0..LATENT_NOISE_DIM {
                    let va = a.sample();
                    let vb = b.sample();
                    assert_eq!(va, vb);
                    assert!(va.is_finite());
                    sum_sq += f64::from(va) * f64::from(va);
                }
                assert!((sum_sq.sqrt() as f32) <= norm_limit);
            }
            a.set_temperature(0.0);
            assert_eq!(a.sample(), 0.0);
        }
        // Verify explicit per-axis rejection clamp still enforces elem_limit when enabled.
        let clamp_cfg = RngConfig {
            noise_clamp: 2.5,
            ..RngConfig::default()
        };
        let elem_limit = 2.5 * scale + 1e-6;
        let mut clamped = CpuNoiseRng::new(42, temp, clamp_cfg);
        for _ in 0..(LATENT_NOISE_DIM * 8) {
            let v = clamped.sample();
            assert!(v.is_finite() && v.abs() <= elem_limit);
        }
    }

    #[test]
    fn spherical_norm_cap_rescales_32d_frames_cleanly() {
        let cap = 3.0_f32;
        let cfg = RngConfig {
            spherical_max_norm: cap,
            ..RngConfig::default()
        };
        let mut rng = CpuNoiseRng::new(1337, 1.0, cfg);
        for _frame in 0..32 {
            let mut sum_sq = 0.0_f64;
            for _ in 0..LATENT_NOISE_DIM {
                let v = rng.sample();
                sum_sq += f64::from(v) * f64::from(v);
            }
            assert!((sum_sq.sqrt() as f32) <= cap + 1e-4);
        }
    }

    #[test]
    fn quant_mode_parses_aliases_and_rejects_unknown() {
        for raw in ["f32", "FP32", "none"] {
            assert_eq!(QuantMode::from_name(raw).unwrap(), QuantMode::F32);
        }
        for raw in ["q80", "q8_0", "Q8"] {
            assert_eq!(QuantMode::from_name(raw).unwrap(), QuantMode::Q80);
        }
        assert_eq!(QuantMode::F32.as_str(), "f32");
        assert_eq!(QuantMode::Q80.as_str(), "q80");
        assert!(QuantMode::from_name("q4k").is_err());
        assert!(QuantMode::from_name("").is_err());
    }
}
