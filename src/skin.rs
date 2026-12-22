/*
######################################################
||                                                  ||
||  File:       skin.rs                             ||
||  Abstract:   Voice skin, steering, prompt cache. ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Voice skin loading, manifest/override parsing, geometric emotion steering
//! (`bures`, `coral`, `tangent-zca`, and legacy `adain`), and key-first in-RAM
//! prompt conditioning cache.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufRead as _;
use std::io::BufReader;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use ptts::tts_model::TTSModel;
use ptts::tts_model::TTSState;
use safetensors::SafeTensors;
use serde::Deserialize;
use serde::Serialize;
use xn::BackendQ;
use xn::Tensor;

use crate::config::DEFAULT_VAR_GAIN;
use crate::config::EMOTION_AXES;
use crate::config::IN_DIM;
use crate::config::ModelSpec;
use crate::config::emotion_intensity_scale;
use crate::config::load_voice_tuning;
use crate::hybrid::HeadBMlp;
use crate::hybrid::HybridRuntimeConfig;
use crate::hybrid::ModelProfile;
use crate::math::PromptDistView;
use crate::math::SpeakerSubspace;
use crate::math::ThinCovFactor;
use crate::math::bures_barycenter_steer;
use crate::math::coral_align_frames;
use crate::math::effective_convex_weights;
use crate::math::frechet_mean_sphere;
use crate::math::normalize_unit;
use crate::math::spherical_exp;
use crate::math::spherical_log;
use crate::mlp::EmotionDeltaMlp;
use crate::tags::EmotionWeight;
use crate::tags::canonical_emotion;
use crate::tags::percent_to_tier;

/// Steering algorithm used when mixing multiple emotions or slider weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SteerMode {
    /// Gaussian Wasserstein-2 (Bures) barycenter for multi-frame covariance
    /// paired with Tangent-Space ZCA + Fréchet mean centroid (default).
    #[default]
    Bures,
    /// Full-covariance CORAL alignment paired with Tangent-Space ZCA + Fréchet
    /// mean centroid.
    Coral,
    /// 1D speaker vector Tangent-Space ZCA + Fréchet mean geodesic shift only.
    TangentZca,
    /// Legacy diagonal per-channel AdaIN + Euclidean centroid delta + L2 lock.
    Adain,
    /// Continuous `SPEC-TTS-MLP-001` Residual Pre-LN Low-Rank Delta MLP.
    Mlp,
}

impl SteerMode {
    /// Parses a CLI `--steer-mode` flag value.
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a known steering mode.
    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bures" | "w2" | "wasserstein" => Ok(Self::Bures),
            "coral" => Ok(Self::Coral),
            "tangent-zca" | "tangent_zca" | "zca" | "frechet" => Ok(Self::TangentZca),
            "adain" | "legacy" | "legacy-adain" => Ok(Self::Adain),
            "mlp" | "delta-mlp" | "pca-mlp" => Ok(Self::Mlp),
            other => bail!(
                "Unknown --steer-mode '{other}'. Expected one of: \
                 bures (default), coral, tangent-zca, adain, mlp"
            ),
        }
    }

    /// Returns the canonical lowercase label for logging and cache keys.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bures => "bures",
            Self::Coral => "coral",
            Self::TangentZca => "tangent-zca",
            Self::Adain => "adain",
            Self::Mlp => "mlp",
        }
    }
}

/// One row from `manifest.jsonl` describing a recorded WAV clip and emotion vector.
#[derive(Deserialize)]
pub struct ManifestRow {
    pub id: String,
    pub wav_path: String,
    pub is_carrier: bool,
    pub emotion_vec_255: Vec<u8>,
}

/// Serialized metadata identifying an anchor bucket and its chosen clip ID.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchorMeta {
    pub bucket: String,
    pub id: String,
}

/// One loaded anchor embedding along with precomputed moments and a lazy covariance factor.
pub struct AnchorEntry {
    pub meta: AnchorMeta,
    pub frames: usize,
    pub emb: Vec<f32>,
    pub mean_f64: Vec<f64>,
    pub std_f32: Vec<f32>,
    cov: OnceLock<ThinCovFactor>,
}

impl AnchorEntry {
    /// Returns the anchor's covariance factor, computing it lazily on first access.
    pub fn cov(&self, emb_dim: usize) -> &ThinCovFactor {
        self.cov
            .get_or_init(|| compute_anchor_cov(&self.emb, self.frames, emb_dim, &self.mean_f64))
    }
}

/// Loaded multi-anchor voice skin with optional `SpeakerSubspace`,
/// optional `SPEC-TTS-MLP-001` prompt MLP (Head A), and optional `SPEC-TTS-HYBRID-001`
/// hidden-state steering MLP (Head B).
pub struct LoadedSkin {
    pub emb_dim: usize,
    pub model_profile: ModelProfile,
    pub anchors: Vec<AnchorEntry>,
    pub subspace: Option<SpeakerSubspace>,
    pub mlp: Option<EmotionDeltaMlp>,
    pub mlp_file: String,
    pub head_b: Option<HeadBMlp>,
    pub hybrid_file: String,
}

/// Steered prompt embedding and diagnostic metadata ready for tensor conversion.
pub struct SteeredResult {
    pub cond_vec: Vec<f32>,
    pub cond_frames: usize,
    pub anchor_bucket: String,
    pub anchor_id: String,
    pub primary_axis: String,
    pub mix_summary: String,
}

/// Cached primed Flow LM KV-cache state stored in RAM for zero-prefill reuse.
pub struct CachedPrompt<Q: BackendQ> {
    pub primed_state: TTSState<Q>,
    pub frames: usize,
    pub anchor_bucket: String,
    pub anchor_id: String,
    pub primary_axis: String,
    pub mix_summary: String,
    pub is_mixed: bool,
}

/// In-RAM primed Flow LM KV-cache prompt cache with key-first lookup.
pub struct PromptCache<Q: BackendQ> {
    pub entries: HashMap<String, CachedPrompt<Q>>,
    pub hits: usize,
    pub misses: usize,
}

impl<Q: BackendQ> PromptCache<Q> {
    /// Creates an empty prompt cache.
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }
}

impl<Q: BackendQ<T = f32, B = xn::CpuDevice>> PromptCache<Q> {
    /// Returns a cached primed KV-cache state or steers, runs `prompt_audio` once,
    /// and caches the result on a miss.
    ///
    /// Computes the canonical cache key *before* running geometric steering or
    /// Flow LM prefill so cache hits skip both matrix steering and audio prefill.
    ///
    /// # Errors
    ///
    /// Returns an error if steering, tensor creation, or `prompt_audio` fails.
    pub fn get_or_build(
        &mut self,
        skin: &LoadedSkin,
        model: &TTSModel<Q>,
        mix: &[EmotionWeight],
        mix_gain: f32,
        steer_mode: SteerMode,
    ) -> Result<(&CachedPrompt<Q>, bool)> {
        let key = skin.cache_key_for_mix(mix, mix_gain, steer_mode);
        if self.entries.contains_key(&key) {
            self.hits += 1;
            return Ok((&self.entries[&key], true));
        }

        self.misses += 1;
        let steered = skin.steer_mix(mix, mix_gain, steer_mode)?;
        let cond_tensor = Tensor::from_vec(
            steered.cond_vec,
            (1, steered.cond_frames, skin.emb_dim),
            model.device(),
        )?;
        let mut primed_state =
            model.init_flow_lm_state(1, model.voice_prompt_len(steered.cond_frames))?;
        model.prompt_audio(&mut primed_state, &cond_tensor)?;
        let is_mixed = mix.iter().filter(|e| e.percent > 0).count() > 1 && mix_gain > 0.0;
        self.entries.insert(
            key.clone(),
            CachedPrompt {
                primed_state,
                frames: steered.cond_frames,
                anchor_bucket: steered.anchor_bucket,
                anchor_id: steered.anchor_id,
                primary_axis: steered.primary_axis,
                mix_summary: steered.mix_summary,
                is_mixed,
            },
        );
        Ok((&self.entries[&key], false))
    }
}

impl<Q: BackendQ> Default for PromptCache<Q> {
    fn default() -> Self {
        Self::new()
    }
}

/// Extracts the bucket key (e.g. `"sarcastic_high"`) from a clip ID (`"sarcastic_high_02"`).
pub fn bucket_key(id: &str) -> String {
    match id.rsplit_once('_') {
        Some((prefix, suffix))
            if !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()) =>
        {
            prefix.to_string()
        }
        _ => id.to_string(),
    }
}

/// Pads a 10-axis (legacy) or 11-axis emotion vector into `[u8; IN_DIM]`.
///
/// # Errors
///
/// Returns an error if `raw.len()` is neither `IN_DIM` nor `IN_DIM - 1`.
pub fn pad_emotion_vec(raw: &[u8]) -> Result<[u8; IN_DIM]> {
    if raw.len() != IN_DIM && raw.len() != IN_DIM - 1 {
        bail!(
            "Expected emotion_vec_255 of length {IN_DIM} (or legacy {}), got {}",
            IN_DIM - 1,
            raw.len()
        );
    }
    let mut out = [0u8; IN_DIM];
    out[..raw.len()].copy_from_slice(raw);
    Ok(out)
}

/// Loads all non-empty JSONL rows from a manifest file.
///
/// # Errors
///
/// Returns an error if the file cannot be opened, contains invalid JSON, or has 0 rows.
pub fn load_manifest(path: &str) -> Result<Vec<ManifestRow>> {
    let file = File::open(path).with_context(|| format!("Cannot open {path}"))?;
    let mut rows = Vec::with_capacity(330);
    for line in BufReader::new(file).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str(&line)?);
        }
    }
    if rows.is_empty() {
        bail!("{path} contained 0 records");
    }
    Ok(rows)
}

/// Loads optional manual anchor overrides from a profile's `anchors.json`.
///
/// # Errors
///
/// Returns an error if the file exists but cannot be read or parsed as JSON.
pub fn load_anchor_overrides(anchors_path: &str) -> Result<HashMap<String, String>> {
    let path = Path::new(anchors_path);
    if !path.is_file() {
        return Ok(HashMap::new());
    }
    let text =
        std::fs::read_to_string(path).with_context(|| format!("Failed to read {anchors_path}"))?;
    let mut map: HashMap<String, String> =
        serde_json::from_str(&text).with_context(|| format!("Invalid JSON in {anchors_path}"))?;
    map.retain(|k, v| !k.starts_with('_') && !v.trim().is_empty());
    Ok(map)
}

/// Computes per-channel mean (`f32`) and standard deviation (`f32`) over active frames.
pub fn compute_anchor_moments(emb: &[f32], frames: usize, emb_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let (mean_f64, std_f32) = compute_anchor_mean_std(emb, frames, emb_dim);
    let mean_f32 = mean_f64.into_iter().map(|v| v as f32).collect();
    (mean_f32, std_f32)
}

fn compute_anchor_mean_std(emb: &[f32], frames: usize, emb_dim: usize) -> (Vec<f64>, Vec<f32>) {
    let active = frames.saturating_sub(2).max(1);
    let mut mean = vec![0.0_f64; emb_dim];
    for f in 0..active {
        let slice = &emb[f * emb_dim..(f + 1) * emb_dim];
        for (m, &v) in mean.iter_mut().zip(slice) {
            *m += f64::from(v);
        }
    }
    let inv_active = 1.0 / active as f64;
    for m in &mut mean {
        *m *= inv_active;
    }

    let mut var = vec![0.0_f64; emb_dim];
    for f in 0..active {
        let slice = &emb[f * emb_dim..(f + 1) * emb_dim];
        for ((vr, &v), &m) in var.iter_mut().zip(slice).zip(&mean) {
            let d = f64::from(v) - m;
            *vr += d * d;
        }
    }
    let std: Vec<f32> = var
        .into_iter()
        .map(|vr| ((vr * inv_active).sqrt() as f32).max(1e-4))
        .collect();
    (mean, std)
}

fn compute_anchor_cov(emb: &[f32], frames: usize, emb_dim: usize, mean: &[f64]) -> ThinCovFactor {
    let active = frames.saturating_sub(2).max(1);
    let mut centered = Vec::with_capacity(active * emb_dim);
    for f in 0..active {
        let slice = &emb[f * emb_dim..(f + 1) * emb_dim];
        for (&v, &m) in slice.iter().zip(mean) {
            centered.push(f64::from(v) - m);
        }
    }
    let denom = (active.saturating_sub(1)).max(1) as f64;
    ThinCovFactor::from_centered_rows(&centered, active, emb_dim, denom, 1e-2)
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let t = st.tensor(name)?;
    let vals = t
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok((vals, t.shape().to_vec()))
}

fn read_i64_tensor(st: &SafeTensors<'_>, name: &str) -> Result<Vec<i64>> {
    let t = st.tensor(name)?;
    Ok(t.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect())
}

impl LoadedSkin {
    /// Loads a `<profile>_<model>.safetensors` voice skin and precomputes per-anchor
    /// covariance factors and the voicebank Tangent-Space ZCA basis.
    ///
    /// # Errors
    ///
    /// Returns an error if the skin file is missing, corrupt, or has a mismatched
    /// embedding dimension for `spec`.
    pub fn load(spec: &ModelSpec) -> Result<Self> {
        let tuning_file = spec.tuning_file();
        let n_tuning = load_voice_tuning(Path::new(&tuning_file))?;
        if n_tuning > 0 {
            println!("Loaded {n_tuning} emotion tuning override(s) from {tuning_file}.");
        }
        let skin_file = spec.skin_file();
        let path = Path::new(&skin_file);
        let bytes = std::fs::read(path).with_context(|| {
            format!(
                "Run `extract --profile {} --tts-model {}` first to create {skin_file}",
                spec.profile_name(),
                spec.label
            )
        })?;
        let st = SafeTensors::deserialize(&bytes)?;

        let anchor_frames = read_i64_tensor(&st, "anchor_frames")?;
        let (anchor_embs_flat, emb_shape) = read_f32_tensor(&st, "anchor_embs_flat")?;
        let metas: Vec<AnchorMeta> = serde_json::from_slice(st.tensor("anchor_meta_json")?.data())?;

        if emb_shape.len() != 2 || emb_shape[1] != spec.emb_dim {
            bail!(
                "Skin {skin_file} has emb_dim {:?}, expected {} for --tts-model {}",
                emb_shape.get(1),
                spec.emb_dim,
                spec.label
            );
        }
        let emb_dim = emb_shape[1];
        let k = anchor_frames.len();
        if k == 0 || metas.len() != k {
            bail!("Corrupt anchor bank metadata in {}", path.display());
        }

        let mut anchors = Vec::with_capacity(k);
        let mut frame_cursor = 0usize;

        for (i, meta) in metas.into_iter().enumerate() {
            let frames = anchor_frames[i] as usize;
            let start = frame_cursor * emb_dim;
            let end = (frame_cursor + frames) * emb_dim;
            if end > anchor_embs_flat.len() {
                bail!("Anchor {i} slice exceeds anchor_embs_flat length");
            }
            let emb = anchor_embs_flat[start..end].to_vec();
            let (mean_f64, std_f32) = compute_anchor_mean_std(&emb, frames, emb_dim);
            anchors.push(AnchorEntry {
                meta,
                frames,
                emb,
                mean_f64,
                std_f32,
                cov: OnceLock::new(),
            });
            frame_cursor += frames;
        }

        let subspace = if spec.has_low_rank_speaker_proj() {
            if let Ok((w_spk, w_shape)) = read_f32_tensor(&st, "speaker_proj_weight") {
                let latent_dim = spec.latent_dim();
                if w_shape != [emb_dim, latent_dim] {
                    bail!(
                        "Skin {skin_file} has speaker_proj_weight shape {w_shape:?}, \
                         expected [{emb_dim}, {latent_dim}]"
                    );
                }
                Some(SpeakerSubspace::from_weight(&w_spk, emb_dim, latent_dim)?)
            } else {
                println!(
                    "NOTE: Skin {skin_file} predates P0 latent-subspace metadata; \
                     re-run `extract` to enable exact {}-D steering.",
                    spec.latent_dim()
                );
                None
            }
        } else {
            None
        };
        let model_profile = ModelProfile::for_kind(spec.kind);
        let mlp_file = spec.mlp_file();
        let mlp_path = Path::new(&mlp_file);
        let mlp = if mlp_path.is_file() {
            Some(EmotionDeltaMlp::load(mlp_path, emb_dim)?)
        } else {
            None
        };
        let hybrid_file = spec.hybrid_file();
        let hybrid_path = Path::new(&hybrid_file);
        let head_b = if hybrid_path.is_file() {
            Some(HeadBMlp::load(hybrid_path, &model_profile)?)
        } else {
            None
        };
        Ok(Self {
            emb_dim,
            model_profile,
            anchors,
            subspace,
            mlp,
            mlp_file,
            head_b,
            hybrid_file,
        })
    }

    /// Predicts the anchored, L2-clamped Head B hidden-state `mood_vec` from raw sliders.
    ///
    /// # Errors
    ///
    /// Returns an error if `<profile>_hybrid_<model>.safetensors` is missing or inference fails.
    pub fn predict_head_b_mood(&self, sliders: &[u8; IN_DIM]) -> Result<Vec<f32>> {
        let head = self.head_b.as_ref().with_context(|| {
            format!(
                "Head B checkpoint '{}' not found. Run `extract-hidden` and \
                 `train_emotion_hybrid.py` before using --hybrid-mode nudge-only/dual-hybrid",
                self.hybrid_file
            )
        })?;
        head.predict_mood_vec(sliders)
    }

    /// Finds an anchor by bucket name, falling back to `neutral_mid` or the first anchor.
    pub fn find_bucket(&self, bucket: &str) -> &AnchorEntry {
        self.anchors
            .iter()
            .find(|a| a.meta.bucket == bucket)
            .or_else(|| self.anchors.iter().find(|a| a.meta.bucket == "neutral_mid"))
            .unwrap_or(&self.anchors[0])
    }

    /// Computes a deterministic cache key without running any steering math.
    pub fn cache_key_for_mix(
        &self,
        mix: &[EmotionWeight],
        mix_gain: f32,
        steer_mode: SteerMode,
    ) -> String {
        let resolved = self.resolve_mix(mix);
        if steer_mode == SteerMode::Mlp {
            let summary = if resolved.is_empty() {
                "neutral 0%".to_string()
            } else {
                resolved
                    .iter()
                    .map(|r| r.3.as_str())
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            return format!("{summary}|m=mlp");
        }
        if resolved.is_empty() {
            return self.find_bucket("neutral_mid").meta.bucket.clone();
        }
        if resolved.len() == 1 || mix_gain <= 0.0 {
            return resolved[0].0.meta.bucket.clone();
        }
        let summary = resolved
            .iter()
            .map(|r| r.3.as_str())
            .collect::<Vec<_>>()
            .join(" + ");
        format!("{summary}|g={mix_gain:.2}|m={}", steer_mode.as_str())
    }

    /// Steers a prompt embedding from one or more [`EmotionWeight`] entries using
    /// the requested [`SteerMode`].
    ///
    /// # Errors
    ///
    /// Returns an error if [`SteerMode::Mlp`] is selected without a loaded MLP
    /// checkpoint or if MLP inference fails.
    pub fn steer_mix(
        &self,
        mix: &[EmotionWeight],
        mix_gain: f32,
        steer_mode: SteerMode,
    ) -> Result<SteeredResult> {
        if steer_mode == SteerMode::Mlp {
            let sliders = mix_to_sliders(mix);
            return self.steer_mlp_sliders(&sliders);
        }
        let resolved = self.resolve_mix(mix);
        if resolved.is_empty() {
            let base = self.find_bucket("neutral_mid");
            return Ok(SteeredResult {
                cond_vec: base.emb.clone(),
                cond_frames: base.frames,
                anchor_bucket: base.meta.bucket.clone(),
                anchor_id: base.meta.id.clone(),
                primary_axis: "neutral".to_string(),
                mix_summary: "neutral 50%".to_string(),
            });
        }

        let primary = resolved[0].0;
        let primary_axis = resolved[0].2.to_string();
        let summary = resolved
            .iter()
            .map(|r| r.3.as_str())
            .collect::<Vec<_>>()
            .join(" + ");

        if resolved.len() == 1 || mix_gain <= 0.0 {
            return Ok(SteeredResult {
                cond_vec: primary.emb.clone(),
                cond_frames: primary.frames,
                anchor_bucket: primary.meta.bucket.clone(),
                anchor_id: primary.meta.id.clone(),
                primary_axis,
                mix_summary: summary,
            });
        }

        let raw_weights: Vec<f64> = resolved.iter().map(|r| f64::from(r.1)).collect();
        let eff_weights = effective_convex_weights(&raw_weights, f64::from(mix_gain));

        let steered = if let Some(ref sub) = self.subspace {
            steer_mix_in_subspace(sub, &resolved, &eff_weights, steer_mode)?
        } else {
            let mean_refs: Vec<&[f64]> = resolved.iter().map(|r| r.0.mean_f64.as_slice()).collect();
            match steer_mode {
                SteerMode::Bures => {
                    let target_mean = mix_centroid_frechet(&mean_refs, &eff_weights, self.emb_dim);
                    let prompts: Vec<PromptDistView<'_>> = resolved
                        .iter()
                        .zip(&eff_weights)
                        .map(|(r, &w)| PromptDistView {
                            emb: &r.0.emb,
                            total_frames: r.0.frames,
                            mean: &r.0.mean_f64,
                            weight: w,
                        })
                        .collect();
                    bures_barycenter_steer(&prompts, self.emb_dim, &target_mean)
                }
                SteerMode::Coral => {
                    let target_mean = mix_centroid_frechet(&mean_refs, &eff_weights, self.emb_dim);
                    let sec_covs: Vec<(&ThinCovFactor, f64)> = resolved[1..]
                        .iter()
                        .zip(&eff_weights[1..])
                        .map(|(r, &w)| (r.0.cov(self.emb_dim), w))
                        .collect();
                    let var_strength = (DEFAULT_VAR_GAIN * 2.0).clamp(0.0, 1.0);
                    coral_align_frames(
                        &primary.emb,
                        primary.frames,
                        self.emb_dim,
                        &primary.mean_f64,
                        primary.cov(self.emb_dim),
                        &target_mean,
                        &sec_covs,
                        var_strength,
                    )
                }
                SteerMode::TangentZca => {
                    let target_mean = mix_centroid_frechet(&mean_refs, &eff_weights, self.emb_dim);
                    apply_tangent_zca_frame_shift(
                        &primary.emb,
                        primary.frames,
                        self.emb_dim,
                        &primary.mean_f64,
                        &target_mean,
                    )
                }
                SteerMode::Adain => steer_legacy_adain(&resolved, self.emb_dim, mix_gain),
                SteerMode::Mlp => unreachable!("Mlp mode returns early above"),
            }
        };

        Ok(SteeredResult {
            cond_vec: steered,
            cond_frames: primary.frames,
            anchor_bucket: primary.meta.bucket.clone(),
            anchor_id: primary.meta.id.clone(),
            primary_axis,
            mix_summary: summary,
        })
    }

    /// Converts an 11-axis `0..=255` slider vector into emotion weights and steers.
    ///
    /// When `steer_mode` is [`SteerMode::Mlp`], passes the raw `0..=255` slider
    /// values directly to the MLP without quantization so `[0; IN_DIM]` recovers
    /// `mean_prompt` identically.
    ///
    /// # Errors
    ///
    /// Returns an error if [`SteerMode::Mlp`] is selected without a loaded MLP
    /// checkpoint or if MLP inference fails.
    pub fn steer_by_sliders(
        &self,
        sliders: &[u8; IN_DIM],
        mix_gain: f32,
        steer_mode: SteerMode,
    ) -> Result<SteeredResult> {
        if steer_mode == SteerMode::Mlp {
            return self.steer_mlp_sliders(sliders);
        }
        let mut mix = Vec::new();
        for (i, &val) in sliders.iter().enumerate() {
            if val >= 15 {
                let pct = ((u16::from(val) * 100) / 255).min(100) as u8;
                mix.push(EmotionWeight {
                    emotion: EMOTION_AXES[i].to_string(),
                    percent: pct,
                });
            }
        }
        self.steer_mix(&mix, mix_gain, steer_mode)
    }

    /// Verifies that checkpoints required by `steer_mode` and `hybrid_cfg` are
    /// loaded and compatible (including exact `hook_layer` parity) so commands
    /// fail fast before synthesis.
    ///
    /// # Errors
    ///
    /// Returns an error if `steer_mode == SteerMode::Mlp` without a loaded Head A
    /// checkpoint, if `hybrid_cfg.mode.uses_head_b()` without a loaded Head B
    /// checkpoint, or if the checkpoint's trained `hook_layer` mismatches
    /// `hybrid_cfg.hook_layer`.
    pub fn ensure_modes_ready(
        &self,
        steer_mode: SteerMode,
        hybrid_cfg: HybridRuntimeConfig,
    ) -> Result<()> {
        if steer_mode == SteerMode::Mlp && self.mlp.is_none() {
            bail!(
                "MLP checkpoint '{}' not found. Run `train-mlp` before using --steer-mode mlp",
                self.mlp_file
            );
        }
        if hybrid_cfg.mode.uses_head_b() {
            let head = self.head_b.as_ref().with_context(|| {
                format!(
                    "Head B checkpoint '{}' not found. Run `extract-hidden` and `train-hybrid` \
                     before using --hybrid-mode {}",
                    self.hybrid_file,
                    hybrid_cfg.mode.as_str()
                )
            })?;
            if let Some(ckpt_layer) = head.hook_layer()
                && ckpt_layer != hybrid_cfg.hook_layer
            {
                bail!(
                    "Head B checkpoint '{}' was trained for hook layer {ckpt_layer}, \
                         but --hook-layer {} was requested",
                    self.hybrid_file,
                    hybrid_cfg.hook_layer
                );
            }
        }
        Ok(())
    }

    fn steer_mlp_sliders(&self, sliders: &[u8; IN_DIM]) -> Result<SteeredResult> {
        let mlp = self.mlp.as_ref().with_context(|| {
            format!(
                "MLP checkpoint '{}' not found. Train it with `train-mlp` \
                 before using --steer-mode mlp",
                self.mlp_file
            )
        })?;
        let base = self.find_bucket("neutral_mid");
        let cond_vec = mlp.steer_anchor(sliders, &base.emb, base.frames, &base.mean_f64)?;
        let mut active: Vec<(&str, u8)> = sliders
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > 0)
            .map(|(i, &v)| (EMOTION_AXES[i], ((u16::from(v) * 100) / 255).min(100) as u8))
            .collect();
        active.sort_by_key(|a| std::cmp::Reverse(a.1));
        let primary_axis = active.first().map_or("neutral", |&(ax, _)| ax).to_string();
        let mix_summary = if active.is_empty() {
            "neutral 0% (zero-anchor)".to_string()
        } else {
            active
                .iter()
                .map(|(ax, pct)| format!("{ax} {pct}%"))
                .collect::<Vec<_>>()
                .join(" + ")
        };
        Ok(SteeredResult {
            cond_vec,
            cond_frames: base.frames,
            anchor_bucket: format!("mlp_k{}", mlp.rank_k()),
            anchor_id: base.meta.id.clone(),
            primary_axis,
            mix_summary,
        })
    }

    fn resolve_mix(&self, mix: &[EmotionWeight]) -> Vec<(&AnchorEntry, f32, &'static str, String)> {
        let mut resolved = Vec::new();
        for item in mix {
            if item.percent == 0 {
                continue;
            }
            let axis = canonical_emotion(&item.emotion);
            let scaled_pct = ((f32::from(item.percent) * emotion_intensity_scale(axis)).round()
                as u8)
                .clamp(1, 100);
            let tier = percent_to_tier(scaled_pct);
            let bucket = format!("{axis}_{tier}");
            let anchor = self.find_bucket(&bucket);
            resolved.push((
                anchor,
                f32::from(item.percent),
                axis,
                format!("{axis} {}%", item.percent),
            ));
        }
        resolved.sort_by(|a, b| b.1.total_cmp(&a.1));
        resolved
    }
}

fn mix_centroid_frechet(vectors: &[&[f64]], eff_weights: &[f64], dim: usize) -> Vec<f64> {
    if vectors.is_empty() || dim == 0 {
        return vec![0.0_f64; dim];
    }
    if vectors.len() == 1 {
        return vectors[0].to_vec();
    }
    let mut units = Vec::with_capacity(vectors.len());
    let mut norms = Vec::with_capacity(vectors.len());
    for &v in vectors {
        let (u, n) = normalize_unit(v);
        units.push(u);
        norms.push(n.max(1e-6));
    }
    let unit_refs: Vec<&[f64]> = units.iter().map(Vec::as_slice).collect();
    let karcher = frechet_mean_sphere(&unit_refs, eff_weights, dim);
    let log_norm: f64 = norms
        .iter()
        .zip(eff_weights)
        .map(|(&r, &w)| w * r.ln())
        .sum();
    let target_norm = log_norm.exp();
    karcher.into_iter().map(|v| v * target_norm).collect()
}

fn steer_mix_in_subspace(
    sub: &SpeakerSubspace,
    resolved: &[(&AnchorEntry, f32, &'static str, String)],
    eff_weights: &[f64],
    steer_mode: SteerMode,
) -> Result<Vec<f32>> {
    let z_dim = sub.latent_dim();
    let mut z_embs = Vec::with_capacity(resolved.len());
    let mut z_means = Vec::with_capacity(resolved.len());
    let mut z_stds = Vec::with_capacity(resolved.len());

    for r in resolved {
        let z = sub.project_frames(&r.0.emb, r.0.frames)?;
        let (m, s) = compute_anchor_mean_std(&z, r.0.frames, z_dim);
        z_embs.push(z);
        z_means.push(m);
        z_stds.push(s);
    }

    let primary_frames = resolved[0].0.frames;
    let mean_refs: Vec<&[f64]> = z_means.iter().map(Vec::as_slice).collect();
    let target_mean = mix_centroid_frechet(&mean_refs, eff_weights, z_dim);

    let steered_z = match steer_mode {
        SteerMode::Bures => {
            let prompts: Vec<PromptDistView<'_>> = resolved
                .iter()
                .enumerate()
                .map(|(i, r)| PromptDistView {
                    emb: &z_embs[i],
                    total_frames: r.0.frames,
                    mean: &z_means[i],
                    weight: eff_weights[i],
                })
                .collect();
            bures_barycenter_steer(&prompts, z_dim, &target_mean)
        }
        SteerMode::Coral => {
            let z_covs: Vec<ThinCovFactor> = resolved
                .iter()
                .enumerate()
                .map(|(i, r)| compute_anchor_cov(&z_embs[i], r.0.frames, z_dim, &z_means[i]))
                .collect();
            let sec_covs: Vec<(&ThinCovFactor, f64)> = z_covs[1..]
                .iter()
                .zip(&eff_weights[1..])
                .map(|(c, &w)| (c, w))
                .collect();
            let var_strength = (DEFAULT_VAR_GAIN * 2.0).clamp(0.0, 1.0);
            coral_align_frames(
                &z_embs[0],
                primary_frames,
                z_dim,
                &z_means[0],
                &z_covs[0],
                &target_mean,
                &sec_covs,
                var_strength,
            )
        }
        SteerMode::TangentZca => apply_tangent_zca_frame_shift(
            &z_embs[0],
            primary_frames,
            z_dim,
            &z_means[0],
            &target_mean,
        ),
        SteerMode::Adain => steer_latent_adain(
            &z_embs[0],
            primary_frames,
            z_dim,
            &z_means,
            &z_stds,
            eff_weights,
        ),
        SteerMode::Mlp => unreachable!("Mlp mode returns early above"),
    };

    sub.lift_frames(&steered_z, primary_frames)
}

fn steer_latent_adain(
    primary_z: &[f32],
    primary_frames: usize,
    z_dim: usize,
    z_means: &[Vec<f64>],
    z_stds: &[Vec<f32>],
    eff_weights: &[f64],
) -> Vec<f32> {
    let mut delta_mean = vec![0.0_f32; z_dim];
    let mut log_std_ratio = vec![0.0_f32; z_dim];
    for i in 1..z_means.len() {
        let w = eff_weights[i] as f32;
        for d in 0..z_dim {
            delta_mean[d] += w * (z_means[i][d] as f32 - z_means[0][d] as f32);
            let ratio = (z_stds[i][d] / z_stds[0][d]).clamp(0.5, 2.0);
            log_std_ratio[d] += w * ratio.ln();
        }
    }

    let mut steered = primary_z.to_vec();
    let active_frames = primary_frames.saturating_sub(2).max(1);
    for f in 0..active_frames {
        let frame = &mut steered[f * z_dim..(f + 1) * z_dim];
        let orig_norm = frame.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for d in 0..z_dim {
            let std_scale = (DEFAULT_VAR_GAIN * log_std_ratio[d])
                .clamp(-0.25, 0.25)
                .exp();
            let p_mean = z_means[0][d] as f32;
            let centered = frame[d] - p_mean;
            frame[d] = p_mean + centered * std_scale + delta_mean[d];
        }
        let new_norm = frame.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let scale = orig_norm / new_norm;
        for v in frame.iter_mut() {
            *v *= scale;
        }
    }
    steered
}

fn apply_tangent_zca_frame_shift(
    primary_emb: &[f32],
    total_frames: usize,
    emb_dim: usize,
    primary_mean: &[f64],
    target_mean: &[f64],
) -> Vec<f32> {
    let mut out = primary_emb.to_vec();
    let active_frames = total_frames.saturating_sub(2).max(1);
    let (src_unit, src_norm) = normalize_unit(primary_mean);
    let (tgt_unit, tgt_norm) = normalize_unit(target_mean);
    let geodesic = spherical_log(&src_unit, &tgt_unit);
    let norm_ratio = if src_norm > 1e-6 {
        tgt_norm / src_norm
    } else {
        1.0
    };

    for f in 0..active_frames {
        let frame = &mut out[f * emb_dim..(f + 1) * emb_dim];
        let frame_f64: Vec<f64> = frame.iter().map(|&v| f64::from(v)).collect();
        let (frame_unit, orig_norm) = normalize_unit(&frame_f64);
        let dot: f64 = frame_unit.iter().zip(&geodesic).map(|(&p, &u)| p * u).sum();
        let proj_tan: Vec<f64> = frame_unit
            .iter()
            .zip(&geodesic)
            .map(|(&p, &u)| u - dot * p)
            .collect();
        let moved = spherical_exp(&frame_unit, &proj_tan);
        let new_norm = orig_norm * norm_ratio;
        for (dst, &v) in frame.iter_mut().zip(&moved) {
            *dst = (v * new_norm) as f32;
        }
    }
    out
}

fn steer_legacy_adain(
    resolved: &[(&AnchorEntry, f32, &'static str, String)],
    emb_dim: usize,
    mix_gain: f32,
) -> Vec<f32> {
    let primary = resolved[0].0;
    let total_w: f32 = resolved.iter().map(|r| r.1).sum::<f32>().max(1.0);
    let mut delta_mean = vec![0.0f32; emb_dim];
    let mut log_std_ratio = vec![0.0f32; emb_dim];

    for &(sec_anchor, raw_w, _, _) in &resolved[1..] {
        let w = raw_w / total_w;
        for d in 0..emb_dim {
            delta_mean[d] += w * (sec_anchor.mean_f64[d] as f32 - primary.mean_f64[d] as f32);
            let ratio = (sec_anchor.std_f32[d] / primary.std_f32[d]).clamp(0.5, 2.0);
            log_std_ratio[d] += w * ratio.ln();
        }
    }

    let mut steered = primary.emb.clone();
    let active_frames = primary.frames.saturating_sub(2).max(1);
    for f in 0..active_frames {
        let frame = &mut steered[f * emb_dim..(f + 1) * emb_dim];
        let orig_norm = frame.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for d in 0..emb_dim {
            let std_scale = (DEFAULT_VAR_GAIN * log_std_ratio[d])
                .clamp(-0.25, 0.25)
                .exp();
            let p_mean = primary.mean_f64[d] as f32;
            let centered = frame[d] - p_mean;
            frame[d] = p_mean + centered * std_scale + mix_gain * delta_mean[d];
        }
        let new_norm = frame.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let scale = orig_norm / new_norm;
        for v in frame.iter_mut() {
            *v *= scale;
        }
    }
    steered
}

/// Converts a tagged [`EmotionWeight`] mix into an 11-axis `0..=255` slider vector.
///
/// Pure `neutral` tags (no non-neutral axis > 0) map to all zeros so Head A and
/// Head B act as a true zero-steer pass-through on `neutral_mid`.
pub fn mix_to_sliders(mix: &[EmotionWeight]) -> [u8; IN_DIM] {
    let mut sliders = [0u8; IN_DIM];
    for item in mix {
        if item.percent == 0 {
            continue;
        }
        let axis = canonical_emotion(&item.emotion);
        if let Some(idx) = EMOTION_AXES.iter().position(|&a| a == axis) {
            let scaled_pct = (f32::from(item.percent.min(100)) * emotion_intensity_scale(axis))
                .clamp(0.0, 100.0);
            let val = ((scaled_pct * 2.55_f32).round().clamp(0.0, 255.0)) as u8;
            sliders[idx] = sliders[idx].max(val);
        }
    }
    if sliders[1..].iter().all(|&v| v == 0) {
        sliders[0] = 0;
    }
    sliders
}
