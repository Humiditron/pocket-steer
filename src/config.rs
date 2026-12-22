/*
######################################################
||                                                  ||
||  File:       config.rs                           ||
||  Abstract:   Model specs, configs, and policies. ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Pocket TTS model specifications (`100m` default, `100m-v2`, `100m-rl`,
//! `18m-base`, `18m-refl`), shared constants, and per-emotion temperature and
//! pause policies.

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::RwLock;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use ptts::tts_model::TTSConfig;
use serde::Deserialize;

pub const IN_DIM: usize = 11;
pub const SAMPLE_RATE: usize = 24_000;
pub const MAX_ANCHOR_FRAMES: usize = 125;
pub const PROMPT_FRAMES_NOM: usize = 60;
pub const MASTER_TIMBRE_PULL: f32 = 0.25;
pub const DEFAULT_MIX_GAIN: f32 = 0.55;
pub const DEFAULT_VAR_GAIN: f32 = 0.35;
pub const DEFAULT_PREP_PACE: f32 = 1.00;
pub const ALL_MODELS: [&str; 5] = ["100m", "100m-v2", "100m-rl", "18m-base", "18m-refl"];
pub const DEFAULT_MANIFEST: &str = "dataset_clean_wavs/manifest.jsonl";
pub const DEFAULT_PROFILE: &str = "sourcherry";
pub const DEFAULT_CHAT_MODEL: &str = "gemini-3.5-flash-lite";
pub const DEFAULT_TEMPLATE_FILE: &str = "template.md";
pub const DEFAULT_CHAT_LOG: &str = "chat_log.txt";
pub const DEFAULT_TTS_MODEL: &str = "100m";

pub const MODEL_REPO: &str = "kyutai/pocket-tts";
pub const TOK_REPO: &str = "kyutai/pocket-tts-without-voice-cloning";

pub const EMOTION_AXES: [&str; IN_DIM] = [
    "neutral",
    "happy",
    "amused",
    "excited",
    "curious",
    "empathetic",
    "sad",
    "annoyed",
    "angry",
    "skeptical",
    "sarcastic",
];

/// Supported Pocket TTS model variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    Full100M,
    V2100M,
    Rl100M,
    Base18M,
    Refl18M,
}

/// Asset, dimensionality, and voice profile specification for a Pocket TTS run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub kind: ModelKind,
    pub label: &'static str,
    pub model_slug: &'static str,
    pub profile: String,
    pub profile_slug: String,
    pub emb_dim: usize,
    pub model_file: &'static str,
    pub model_rev: &'static str,
    pub tok_file: &'static str,
    pub tok_rev: &'static str,
}

impl ModelSpec {
    /// Resolves a CLI model name (`100m`, `100m-v2`, `100m-rl`, `18m-base`, or
    /// `18m-refl`) and voice profile name into a [`ModelSpec`].
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a known model identifier or if
    /// `profile_raw` is empty or contains non-slug characters.
    pub fn from_name_and_profile(raw: &str, profile_raw: &str) -> Result<Self> {
        let profile = profile_raw.trim();
        if profile.is_empty()
            || !profile
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            bail!(
                "Invalid --profile '{profile_raw}'. \
                 Use non-empty ASCII letters, digits, '_' or '-'."
            );
        }
        let profile_slug = profile.to_ascii_lowercase();
        let profile_display = profile.to_string();

        match raw.trim().to_ascii_lowercase().as_str() {
            "100m" | "full" | "english" => Ok(Self {
                kind: ModelKind::Full100M,
                label: "100m",
                model_slug: "100m",
                profile: profile_display,
                profile_slug,
                emb_dim: 1024,
                model_file: "tts_b6369a24.safetensors",
                model_rev: "427e3d61b276ed69fdd03de0d185fa8a8d97fc5b",
                tok_file: "tokenizer.model",
                tok_rev: "main",
            }),
            "100m-v2" | "2026-10" | "english_2026-10" => Ok(Self {
                kind: ModelKind::V2100M,
                label: "100m-v2",
                model_slug: "100m_v2",
                profile: profile_display,
                profile_slug,
                emb_dim: 1024,
                model_file: "languages/english_2026-10/model.safetensors",
                model_rev: "db04f0e653473e5c7333c69686ac92b7460b0c1d",
                tok_file: "languages/english_2026-09/tokenizer.model",
                tok_rev: "main",
            }),
            "100m-rl" | "wer-rl" | "english_2026-10_wer_rl" => Ok(Self {
                kind: ModelKind::Rl100M,
                label: "100m-rl",
                model_slug: "100m_rl",
                profile: profile_display,
                profile_slug,
                emb_dim: 1024,
                model_file: "languages/english_2026-10_wer_rl/model.safetensors",
                model_rev: "64d365c78d353ddeadadf12dd2a2baaeeb7ae602",
                tok_file: "languages/english_2026-09/tokenizer.model",
                tok_rev: "main",
            }),
            "18m-base" | "18m" | "base" => Ok(Self {
                kind: ModelKind::Base18M,
                label: "18m-base",
                model_slug: "18m_base",
                profile: profile_display,
                profile_slug,
                emb_dim: 512,
                model_file: "languages/english_18m_2026-10/model.safetensors",
                model_rev: "main",
                tok_file: "languages/english_18m_2026-10/tokenizer.model",
                tok_rev: "08ffc58775e62aad9409511b9591c9af626270f3",
            }),
            "18m-refl" | "refl" => Ok(Self {
                kind: ModelKind::Refl18M,
                label: "18m-refl",
                model_slug: "18m_refl",
                profile: profile_display,
                profile_slug,
                emb_dim: 512,
                model_file: "languages/english_18m_refl_2026-10/model.safetensors",
                model_rev: "db04f0e653473e5c7333c69686ac92b7460b0c1d",
                tok_file: "languages/english_18m_refl_2026-10/tokenizer.model",
                tok_rev: "08ffc58775e62aad9409511b9591c9af626270f3",
            }),
            other => bail!(
                "Unknown --tts-model '{other}'. Expected one of: \
                 100m (default), 100m-v2, 100m-rl, 18m-base, 18m-refl"
            ),
        }
    }

    /// Returns the display name of the active voice profile.
    pub fn profile_name(&self) -> &str {
        &self.profile
    }

    /// Returns the pre-projection Mimi speaker latent width for this model variant.
    pub const fn latent_dim(&self) -> usize {
        match self.kind {
            ModelKind::Full100M => 512,
            ModelKind::V2100M | ModelKind::Rl100M | ModelKind::Base18M | ModelKind::Refl18M => 32,
        }
    }

    /// Returns `true` when `flow_lm.speaker_proj_weight` embeds a lower-rank Mimi
    /// latent space into a higher-dimensional Flow LM prompt space.
    pub const fn has_low_rank_speaker_proj(&self) -> bool {
        self.latent_dim() < self.emb_dim
    }

    /// Returns the per-profile working directory (`profiles/<profile>`).
    pub fn profile_dir(&self) -> String {
        format!("profiles/{}", self.profile_slug)
    }

    /// Returns the voice skin path (`profiles/<profile>/tensors/<profile>_<model>.safetensors`).
    pub fn skin_file(&self) -> String {
        format!(
            "{}/tensors/{}_{}.safetensors",
            self.profile_dir(),
            self.profile_slug,
            self.model_slug
        )
    }

    /// Returns the extracted dataset path (`profiles/<profile>/tensors/<profile>_dataset_<model>.safetensors`).
    pub fn dataset_file(&self) -> String {
        format!(
            "{}/tensors/{}_dataset_{}.safetensors",
            self.profile_dir(),
            self.profile_slug,
            self.model_slug
        )
    }

    /// Returns the trained emotion MLP checkpoint path (`profiles/<profile>/tensors/<profile>_mlp_<model>.safetensors`).
    pub fn mlp_file(&self) -> String {
        format!(
            "{}/tensors/{}_mlp_{}.safetensors",
            self.profile_dir(),
            self.profile_slug,
            self.model_slug
        )
    }

    /// Returns the trained `SPEC-TTS-HYBRID-001` Head B checkpoint path
    /// (`profiles/<profile>/tensors/<profile>_hybrid_<model>.safetensors`).
    pub fn hybrid_file(&self) -> String {
        format!(
            "{}/tensors/{}_hybrid_{}.safetensors",
            self.profile_dir(),
            self.profile_slug,
            self.model_slug
        )
    }

    /// Returns the extracted Flow LM hidden-state dataset path
    /// (`profiles/<profile>/tensors/<profile>_hidden_<model>.safetensors`).
    pub fn hidden_file(&self) -> String {
        format!(
            "{}/tensors/{}_hidden_{}.safetensors",
            self.profile_dir(),
            self.profile_slug,
            self.model_slug
        )
    }

    /// Returns the demo output root directory (`profiles/<profile>/demos`).
    pub fn demo_dir(&self) -> String {
        format!("{}/demos", self.profile_dir())
    }

    /// Returns the optional per-profile live emotion tuning sidecar path
    /// (`profiles/<profile>/tuning.json`).
    pub fn tuning_file(&self) -> String {
        format!("{}/tuning.json", self.profile_dir())
    }

    /// Returns the optional per-profile manual anchor override path
    /// (`profiles/<profile>/anchors.json`).
    pub fn anchors_file(&self) -> String {
        format!("{}/anchors.json", self.profile_dir())
    }

    /// Builds the Pocket TTS architecture configuration for this model variant.
    ///
    /// # Errors
    ///
    /// Returns an error if JSON deserialization into `TTSConfig` fails.
    pub fn build_config(&self) -> Result<TTSConfig> {
        match self.kind {
            ModelKind::Full100M => tts_config_100m(false),
            ModelKind::V2100M | ModelKind::Rl100M => tts_config_100m(true),
            ModelKind::Base18M | ModelKind::Refl18M => tts_config_18m(),
        }
    }
}

/// Optional per-emotion runtime overrides loaded from `profiles/<profile>/tuning.json`.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct AxisTuning {
    pub intensity_scale: Option<f32>,
    pub hybrid_alpha_scale: Option<f32>,
    pub temp: Option<f32>,
    pub pause_ms: Option<usize>,
}

static ACTIVE_VOICE_TUNING: OnceLock<RwLock<HashMap<String, AxisTuning>>> = OnceLock::new();

fn tuning_store() -> &'static RwLock<HashMap<String, AxisTuning>> {
    ACTIVE_VOICE_TUNING.get_or_init(|| RwLock::new(HashMap::new()))
}

fn active_axis_tuning(axis: &str) -> Option<AxisTuning> {
    let guard = tuning_store().read().ok()?;
    guard.get(axis).copied()
}

/// Loads optional per-emotion tuning overrides from `profiles/<profile>/tuning.json`.
///
/// Clears any previously loaded overrides first so switching profiles never
/// leaks stale values. Returns the number of emotion entries loaded (`0` if
/// the file does not exist).
///
/// # Errors
///
/// Returns an error if the file exists but cannot be read, contains invalid
/// JSON, or specifies out-of-range values.
pub fn load_voice_tuning(path: &Path) -> Result<usize> {
    let mut parsed_map: HashMap<String, AxisTuning> = HashMap::new();
    if path.is_file() {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let root: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
            .with_context(|| format!("Invalid JSON in {}", path.display()))?;
        for (key, val) in root {
            if key.starts_with('_') {
                continue;
            }
            let entry: AxisTuning = serde_json::from_value(val).with_context(|| {
                format!("Invalid tuning entry for '{key}' in {}", path.display())
            })?;
            if let Some(s) = entry.intensity_scale
                && (!s.is_finite() || !(0.0..=2.0).contains(&s))
            {
                bail!("intensity_scale for '{key}' ({s}) must be in [0.0, 2.0]");
            }
            if let Some(a) = entry.hybrid_alpha_scale
                && (!a.is_finite() || !(0.0..=2.0).contains(&a))
            {
                bail!("hybrid_alpha_scale for '{key}' ({a}) must be in [0.0, 2.0]");
            }
            if let Some(t) = entry.temp
                && (!t.is_finite() || !(0.10..=1.20).contains(&t))
            {
                bail!("temp for '{key}' ({t}) must be in [0.10, 1.20]");
            }
            if let Some(p) = entry.pause_ms
                && p > 2000
            {
                bail!("pause_ms for '{key}' ({p}) must be <= 2000");
            }
            parsed_map.insert(key.trim().to_ascii_lowercase(), entry);
        }
    }
    let count = parsed_map.len();
    let mut guard = tuning_store()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = parsed_map;
    Ok(count)
}

/// Returns the default synthesis temperature for a canonical emotion axis.
///
/// Checks `profiles/<profile>/tuning.json` overrides first, then uses a neutral
/// voice-agnostic default (`0.60`).
pub fn emotion_default_temp(axis: &str) -> f32 {
    if let Some(t) = active_axis_tuning(axis).and_then(|v| v.temp) {
        return t;
    }
    0.60
}

/// Returns a per-emotion intensity multiplier used when mapping tag percentages
/// to anchor buckets and Head A / Head B sliders.
///
/// Checks `profiles/<profile>/tuning.json` overrides first, then uses `1.00`.
pub fn emotion_intensity_scale(axis: &str) -> f32 {
    if let Some(s) = active_axis_tuning(axis).and_then(|v| v.intensity_scale) {
        return s;
    }
    1.00
}

/// Returns a per-emotion multiplier for Head B hybrid steering alpha.
///
/// Checks `profiles/<profile>/tuning.json` overrides first, then uses `1.00`.
pub fn emotion_hybrid_alpha_scale(axis: &str) -> f32 {
    if let Some(a) = active_axis_tuning(axis).and_then(|v| v.hybrid_alpha_scale) {
        return a;
    }
    1.00
}

/// Computes a weighted Head B hybrid alpha multiplier across one or more
/// active emotion axes.
pub fn blend_hybrid_alpha_scale(weights: &[(&str, f32)]) -> f32 {
    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for &(axis, w) in weights {
        if w > 0.0 {
            num += emotion_hybrid_alpha_scale(axis) * w;
            den += w;
        }
    }
    if den <= 1e-6 { 1.0 } else { num / den }
}

/// Minimum prosodic pause floor in milliseconds (excludes `< 100 ms` plosive stop closures).
pub const PAUSE_FLOOR_MS: f32 = 100.0;

/// Returns the shifted-exponential pause time constant `tau` (in ms) for an emotion
/// axis, calibrated from prosodic silence gaps (`>= 100 ms`) measured across the
/// voice dataset (`mean_pause = PAUSE_FLOOR_MS + tau`, `lambda = 1 / tau`).
pub fn mood_pause_tau_ms(axis: &str) -> f32 {
    match axis {
        "sad" => 212.0,
        "empathetic" => 197.0,
        "happy" => 196.0,
        "skeptical" => 182.0,
        "curious" => 178.0,
        "amused" => 171.0,
        "sarcastic" => 144.0,
        "excited" => 109.0,
        "neutral" => 99.0,
        "angry" => 95.0,
        "annoyed" => 57.0,
        _ => 161.0,
    }
}

/// Returns the inter-segment silence duration in milliseconds for an emotion axis.
pub fn mood_pause_ms(axis: &str) -> usize {
    if let Some(p) = active_axis_tuning(axis).and_then(|v| v.pause_ms) {
        return p;
    }
    (PAUSE_FLOOR_MS + mood_pause_tau_ms(axis)).round() as usize
}

/// Computes a weighted inter-segment pause duration across one or more active
/// emotion axes.
pub fn blend_mood_pause_ms(weights: &[(&str, f32)]) -> usize {
    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for &(axis, w) in weights {
        if w > 0.0 {
            num += mood_pause_ms(axis) as f32 * w;
            den += w;
        }
    }
    if den <= 1e-6 {
        (PAUSE_FLOOR_MS + 161.0) as usize
    } else {
        (num / den).round() as usize
    }
}

fn tts_config_100m(insert_bos_before_voice: bool) -> Result<TTSConfig> {
    let mimi = serde_json::json!({
        "channels": 1,
        "sample_rate": 24000,
        "frame_rate": 12.5,
        "dimension": 512,
        "quantizer_dimension": 32,
        "quantizer_output_dimension": 512,
        "n_filters": 64,
        "n_residual_layers": 1,
        "ratios": [6, 5, 4],
        "kernel_size": 7,
        "last_kernel_size": 3,
        "residual_kernel_size": 3,
        "dilation_base": 2,
        "compress": 2,
        "transformer_d_model": 512,
        "transformer_num_heads": 8,
        "transformer_num_layers": 2,
        "transformer_layer_scale": 0.01,
        "transformer_context": 250,
        "transformer_max_period": 10000.0,
        "transformer_dim_feedforward": 2048,
        "downsample_channel_wise": false,
        "inner_dim": if insert_bos_before_voice { 32 } else { 512 }
    });
    let prefix_sinks = if insert_bos_before_voice {
        serde_json::json!({ "speaker_wavs": {} })
    } else {
        serde_json::json!({})
    };
    let cfg = serde_json::json!({
        "flow_lm": {
            "d_model": 1024,
            "num_heads": 16,
            "num_layers": 6,
            "dim_feedforward": 4096,
            "max_period": 10000.0,
            "n_bins": 4000,
            "lut_dim": 1024,
            "flow_dim": 512,
            "flow_depth": 6,
            "ldim": 32,
            "attn_dim": null,
            "num_kv_heads": null,
            "lut_rank": null
        },
        "mimi": mimi,
        "speaker_mimi": null,
        "prefix_sinks": prefix_sinks,
        "cfg_null_audio_empty": insert_bos_before_voice,
        "lsd_decode_steps": 1,
        "eos_threshold": -4.0,
        "model_id": null
    });
    Ok(serde_json::from_value(cfg)?)
}

fn tts_config_18m() -> Result<TTSConfig> {
    let mimi = serde_json::json!({
        "channels": 1,
        "sample_rate": 24000,
        "frame_rate": 12.5,
        "dimension": 512,
        "quantizer_dimension": 32,
        "quantizer_output_dimension": 128,
        "n_filters": 64,
        "n_residual_layers": 1,
        "ratios": [6, 5, 4],
        "kernel_size": 7,
        "last_kernel_size": 3,
        "residual_kernel_size": 3,
        "dilation_base": 2,
        "compress": 2,
        "transformer_d_model": 512,
        "transformer_num_heads": 8,
        "transformer_num_layers": 2,
        "transformer_layer_scale": 0.01,
        "transformer_context": 249,
        "transformer_max_period": 10000.0,
        "transformer_dim_feedforward": 2048,
        "downsample_channel_wise": false,
        "inner_dim": 32
    });
    let decoder_mimi = serde_json::json!({
        "channels": 1,
        "sample_rate": 24000,
        "frame_rate": 12.5,
        "dimension": 128,
        "quantizer_dimension": 32,
        "quantizer_output_dimension": 128,
        "n_filters": 32,
        "n_residual_layers": 1,
        "ratios": [6, 5, 4],
        "kernel_size": 3,
        "last_kernel_size": 3,
        "residual_kernel_size": 3,
        "dilation_base": 2,
        "compress": 2,
        "transformer_d_model": 128,
        "transformer_num_heads": 4,
        "transformer_num_layers": 12,
        "transformer_layer_scale": 0.01,
        "transformer_context": 49,
        "transformer_max_period": 10000.0,
        "transformer_dim_feedforward": 384,
        "downsample_channel_wise": false,
        "inner_dim": 32
    });
    let cfg = serde_json::json!({
        "flow_lm": {
            "d_model": 512,
            "num_heads": 8,
            "num_layers": 8,
            "dim_feedforward": 512,
            "max_period": 10000.0,
            "n_bins": 4000,
            "lut_dim": 512,
            "flow_dim": 192,
            "flow_depth": 4,
            "ldim": 32,
            "flow_type": "drifting",
            "z_dim": 64,
            "attn_dim": null,
            "num_kv_heads": null,
            "lut_rank": null
        },
        "mimi": decoder_mimi,
        "speaker_mimi": {
            "prefix": "mimi",
            "mimi": mimi
        },
        "prefix_sinks": { "speaker_wavs": {} },
        "cfg_null_audio_empty": true,
        "lsd_decode_steps": 1,
        "eos_threshold": -1.0,
        "model_id": null
    });
    Ok(serde_json::from_value(cfg)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_paths_and_validation() {
        let sc = ModelSpec::from_name_and_profile("100m", "SourCherry").unwrap();
        assert_eq!(sc.profile_name(), "SourCherry");
        assert_eq!(sc.profile_dir(), "profiles/sourcherry");
        assert_eq!(
            sc.skin_file(),
            "profiles/sourcherry/tensors/sourcherry_100m.safetensors"
        );
        assert_eq!(
            sc.dataset_file(),
            "profiles/sourcherry/tensors/sourcherry_dataset_100m.safetensors"
        );
        assert_eq!(
            sc.mlp_file(),
            "profiles/sourcherry/tensors/sourcherry_mlp_100m.safetensors"
        );
        assert_eq!(
            sc.hybrid_file(),
            "profiles/sourcherry/tensors/sourcherry_hybrid_100m.safetensors"
        );
        assert_eq!(
            sc.hidden_file(),
            "profiles/sourcherry/tensors/sourcherry_hidden_100m.safetensors"
        );
        assert_eq!(sc.demo_dir(), "profiles/sourcherry/demos");
        assert_eq!(sc.tuning_file(), "profiles/sourcherry/tuning.json");
        assert_eq!(sc.anchors_file(), "profiles/sourcherry/anchors.json");

        let custom = ModelSpec::from_name_and_profile("18m-base", "nova_v2").unwrap();
        assert_eq!(
            custom.skin_file(),
            "profiles/nova_v2/tensors/nova_v2_18m_base.safetensors"
        );
        assert_eq!(
            custom.dataset_file(),
            "profiles/nova_v2/tensors/nova_v2_dataset_18m_base.safetensors"
        );
        assert_eq!(
            custom.mlp_file(),
            "profiles/nova_v2/tensors/nova_v2_mlp_18m_base.safetensors"
        );
        assert_eq!(
            custom.hybrid_file(),
            "profiles/nova_v2/tensors/nova_v2_hybrid_18m_base.safetensors"
        );
        assert_eq!(
            custom.hidden_file(),
            "profiles/nova_v2/tensors/nova_v2_hidden_18m_base.safetensors"
        );
        assert_eq!(custom.demo_dir(), "profiles/nova_v2/demos");
        assert_eq!(custom.tuning_file(), "profiles/nova_v2/tuning.json");
        assert_eq!(custom.anchors_file(), "profiles/nova_v2/anchors.json");

        assert!(ModelSpec::from_name_and_profile("100m", "../bad").is_err());
        assert!(ModelSpec::from_name_and_profile("100m", "   ").is_err());

        assert_eq!(sc.build_config().unwrap().mimi.inner_dim, Some(512));
        let rl = ModelSpec::from_name_and_profile("100m-rl", "SourCherry").unwrap();
        assert_eq!(rl.build_config().unwrap().mimi.inner_dim, Some(32));
        let v2 = ModelSpec::from_name_and_profile("100m-v2", "SourCherry").unwrap();
        assert_eq!(v2.build_config().unwrap().mimi.inner_dim, Some(32));
        assert_eq!(
            ALL_MODELS,
            ["100m", "100m-v2", "100m-rl", "18m-base", "18m-refl"]
        );
    }
}
