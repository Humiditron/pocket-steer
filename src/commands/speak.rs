/*
######################################################
||                                                  ||
||  File:       speak.rs                            ||
||  Abstract:   Synthesis, export, and demo cmds.   ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Offline synthesis, batch JSONL rendering, KV-cache voice state export, and
//! full evaluation demo suite subcommands (`speak-tags`, `speak-batch`,
//! `speak-raw`, `speak`, `synth`, `demo-all`, `demo-ab`).

use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use ptts::transformer::LayerAttentionState;
use safetensors::serialize_to_file;
use safetensors::tensor::Dtype;
use safetensors::tensor::TensorView;
use serde::Deserialize;
use xn::BackendQ;
use xn::Tensor;
use xn::WithDTypeF;

use crate::assets::CpuF32;
use crate::assets::CpuQ80;
use crate::assets::QuantMode;
use crate::assets::RngConfig;
use crate::assets::load_tts_and_encoder;
use crate::assets::load_tts_only;
use crate::audio::MasterProfile;
use crate::audio::polish_playback_segment_with_profile;
use crate::audio::read_wav_mono_24k_prompt;
use crate::audio::write_wav_direct;
use crate::config::ALL_MODELS;
use crate::config::EMOTION_AXES;
use crate::config::IN_DIM;
use crate::config::ModelSpec;
use crate::config::SAMPLE_RATE;
use crate::config::blend_hybrid_alpha_scale;
use crate::config::emotion_default_temp;
use crate::hybrid::ALPHA_MAX;
use crate::hybrid::ALPHA_MIN;
use crate::hybrid::ActiveHiddenNudge;
use crate::hybrid::HybridMode;
use crate::hybrid::HybridRuntimeConfig;
use crate::hybrid::ModelProfile;
use crate::skin::LoadedSkin;
use crate::skin::PromptCache;
use crate::skin::SteerMode;
use crate::synth::synth_tagged_stream;
use crate::synth::synth_tagged_to_pcm;
use crate::synth::synthesize_from_tensor;
use crate::synth::synthesize_from_tensor_with_nudge;

/// Synthesizes a tagged LLM dialogue stream to a WAV file.
///
/// # Errors
///
/// Returns an error if skin loading, model loading, synthesis, or WAV writing fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
pub fn cmd_speak_tags(
    spec: &ModelSpec,
    out_wav_path: &str,
    tagged_text: &str,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_speak_tags_impl::<CpuF32>(
            spec,
            out_wav_path,
            tagged_text,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
        ),
        QuantMode::Q80 => cmd_speak_tags_impl::<CpuQ80>(
            spec,
            out_wav_path,
            tagged_text,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
fn cmd_speak_tags_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    out_wav_path: &str,
    tagged_text: &str,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
) -> Result<()> {
    let skin = LoadedSkin::load(spec)?;
    skin.ensure_modes_ready(steer_mode, hybrid_cfg)?;
    let model = load_tts_only::<Q>(spec)?;
    let mut cache = PromptCache::<Q>::new();
    synth_tagged_stream(
        &model,
        &skin,
        &mut cache,
        tagged_text,
        Path::new(out_wav_path),
        mix_gain,
        steer_mode,
        hybrid_cfg,
        master_profile,
        temp_override,
        rng_cfg,
    )
}

/// JSONL job row accepted by `speak-batch`.
#[derive(Debug, Deserialize)]
pub struct BatchJob {
    pub out_wav: String,
    pub tagged_text: String,
    #[serde(default)]
    pub mix_gain: Option<f32>,
    #[serde(default)]
    pub steer_mode: Option<String>,
    #[serde(default)]
    pub hybrid_mode: Option<String>,
    #[serde(default)]
    pub hybrid_alpha: Option<f32>,
    #[serde(default)]
    pub hook_layer: Option<usize>,
    #[serde(default)]
    pub master_profile: Option<String>,
    #[serde(default)]
    pub temp: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub bures_mix: Option<f32>,
}

struct ResolvedBatchJob {
    out_wav: PathBuf,
    tagged_text: String,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp: Option<f32>,
    rng_cfg: RngConfig,
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit default CLI synthesis parameters"
)]
fn resolve_batch_job(
    job: BatchJob,
    line_no: usize,
    model_profile: &ModelProfile,
    default_mix_gain: f32,
    default_steer_mode: SteerMode,
    default_hybrid_cfg: HybridRuntimeConfig,
    default_master_profile: MasterProfile,
    default_temp: Option<f32>,
    default_rng_cfg: RngConfig,
) -> Result<ResolvedBatchJob> {
    if job.out_wav.trim().is_empty() {
        bail!("line {line_no}: out_wav must not be empty");
    }
    if job.tagged_text.trim().is_empty() {
        bail!("line {line_no}: tagged_text must not be empty");
    }

    let mix_gain = job.mix_gain.unwrap_or(default_mix_gain);
    if !mix_gain.is_finite() || mix_gain < 0.0 {
        bail!("line {line_no}: mix_gain must be a finite non-negative float");
    }

    let temp = job.temp.or(default_temp);
    if let Some(t) = temp
        && (!t.is_finite() || t < 0.0)
    {
        bail!("line {line_no}: temp must be a finite non-negative float");
    }

    let steer_mode = match job.steer_mode.as_deref() {
        Some(raw) => SteerMode::from_name(raw)
            .with_context(|| format!("line {line_no}: invalid steer_mode '{raw}'"))?,
        None => default_steer_mode,
    };
    let hybrid_mode = match job.hybrid_mode.as_deref() {
        Some(raw) => HybridMode::from_name(raw)
            .with_context(|| format!("line {line_no}: invalid hybrid_mode '{raw}'"))?,
        None => default_hybrid_cfg.mode,
    };
    let hybrid_alpha = job.hybrid_alpha.unwrap_or(default_hybrid_cfg.alpha);
    let hook_layer = job.hook_layer.or(Some(default_hybrid_cfg.hook_layer));
    let bures_mix = job.bures_mix.unwrap_or(default_hybrid_cfg.bures_mix);
    let hybrid_cfg =
        HybridRuntimeConfig::build(model_profile, hybrid_mode, hybrid_alpha, hook_layer)
            .and_then(|cfg| cfg.with_bures_mix(bures_mix))
            .with_context(|| format!("line {line_no}: invalid hybrid configuration"))?;

    let master_profile = match job.master_profile.as_deref() {
        Some(raw) => MasterProfile::from_name(raw)
            .with_context(|| format!("line {line_no}: invalid master_profile '{raw}'"))?,
        None => default_master_profile,
    };

    let rng_cfg = RngConfig {
        seed: job.seed.unwrap_or(default_rng_cfg.seed),
        ..default_rng_cfg
    };

    Ok(ResolvedBatchJob {
        out_wav: PathBuf::from(job.out_wav),
        tagged_text: job.tagged_text,
        mix_gain,
        steer_mode,
        hybrid_cfg,
        master_profile,
        temp,
        rng_cfg,
    })
}

/// Renders a JSONL batch of tagged dialogue jobs with one model load and a
/// shared primed KV-cache [`PromptCache`].
///
/// All JSONL lines and mode overrides are parsed and validated before loading
/// the voice skin or model weights.
///
/// # Errors
///
/// Returns an error if the JSONL file cannot be read, any job is malformed or
/// incompatible with the loaded skin, model loading fails, or any job fails to
/// synthesize.
#[expect(clippy::too_many_arguments, reason = "explicit CLI synthesis defaults")]
pub fn cmd_speak_batch(
    spec: &ModelSpec,
    jobs_jsonl_path: &str,
    default_mix_gain: f32,
    default_steer_mode: SteerMode,
    default_hybrid_cfg: HybridRuntimeConfig,
    default_master_profile: MasterProfile,
    default_temp: Option<f32>,
    default_rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_speak_batch_impl::<CpuF32>(
            spec,
            jobs_jsonl_path,
            default_mix_gain,
            default_steer_mode,
            default_hybrid_cfg,
            default_master_profile,
            default_temp,
            default_rng_cfg,
            quant,
        ),
        QuantMode::Q80 => cmd_speak_batch_impl::<CpuQ80>(
            spec,
            jobs_jsonl_path,
            default_mix_gain,
            default_steer_mode,
            default_hybrid_cfg,
            default_master_profile,
            default_temp,
            default_rng_cfg,
            quant,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "explicit CLI synthesis defaults")]
fn cmd_speak_batch_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    jobs_jsonl_path: &str,
    default_mix_gain: f32,
    default_steer_mode: SteerMode,
    default_hybrid_cfg: HybridRuntimeConfig,
    default_master_profile: MasterProfile,
    default_temp: Option<f32>,
    default_rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    let raw = std::fs::read_to_string(jobs_jsonl_path)
        .with_context(|| format!("Failed reading batch JSONL '{jobs_jsonl_path}'"))?;
    let model_profile = ModelProfile::for_kind(spec.kind);
    let mut jobs: Vec<ResolvedBatchJob> = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let parsed: BatchJob = serde_json::from_str(trimmed)
            .with_context(|| format!("line {line_no}: invalid JSONL job in '{jobs_jsonl_path}'"))?;
        jobs.push(resolve_batch_job(
            parsed,
            line_no,
            &model_profile,
            default_mix_gain,
            default_steer_mode,
            default_hybrid_cfg,
            default_master_profile,
            default_temp,
            default_rng_cfg,
        )?);
    }
    if jobs.is_empty() {
        bail!("No jobs found in '{jobs_jsonl_path}'");
    }

    let skin = LoadedSkin::load(spec)?;
    for (idx, job) in jobs.iter().enumerate() {
        skin.ensure_modes_ready(job.steer_mode, job.hybrid_cfg)
            .with_context(|| format!("job {}: mode check failed", idx + 1))?;
    }
    let model = load_tts_only::<Q>(spec)?;
    let mut cache = PromptCache::<Q>::new();

    let t0 = Instant::now();
    let mut passed = 0usize;
    let total_jobs = jobs.len();
    for (idx, job) in jobs.iter().enumerate() {
        if let Some(parent) = job.out_wav.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "job {}: failed creating output dir '{}'",
                    idx + 1,
                    parent.display()
                )
            })?;
        }
        let job_t0 = Instant::now();
        synth_tagged_stream(
            &model,
            &skin,
            &mut cache,
            &job.tagged_text,
            &job.out_wav,
            job.mix_gain,
            job.steer_mode,
            job.hybrid_cfg,
            job.master_profile,
            job.temp,
            job.rng_cfg,
        )
        .with_context(|| format!("job {} ({}) failed", idx + 1, job.out_wav.display()))?;
        println!(
            "BATCH_JOB {}/{total_jobs}: {}ms | {}",
            idx + 1,
            job_t0.elapsed().as_millis(),
            job.out_wav.display()
        );
        passed += 1;
    }

    let elapsed_ms = t0.elapsed().as_millis();
    println!(
        "Batch complete [{}/{}/{}]: {passed}/{total_jobs} passed in {elapsed_ms}ms \
         (cache hits={}, misses={}).",
        spec.profile_name(),
        spec.label,
        quant.as_str(),
        cache.hits,
        cache.misses
    );
    Ok(())
}

/// Synthesizes speech directly from a single reference WAV file without a skin.
///
/// # Errors
///
/// Returns an error if model loading, WAV reading, encoding, or synthesis fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
pub fn cmd_speak_raw(
    spec: &ModelSpec,
    out_wav_path: &str,
    ref_wav_path: &str,
    text: &str,
    master_profile: MasterProfile,
    temp: f32,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_speak_raw_impl::<CpuF32>(
            spec,
            out_wav_path,
            ref_wav_path,
            text,
            master_profile,
            temp,
            rng_cfg,
            quant,
        ),
        QuantMode::Q80 => cmd_speak_raw_impl::<CpuQ80>(
            spec,
            out_wav_path,
            ref_wav_path,
            text,
            master_profile,
            temp,
            rng_cfg,
            quant,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
fn cmd_speak_raw_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    out_wav_path: &str,
    ref_wav_path: &str,
    text: &str,
    master_profile: MasterProfile,
    temp: f32,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    let (model, encoder) = load_tts_and_encoder::<Q>(spec)?;
    let samples = read_wav_mono_24k_prompt(Path::new(ref_wav_path))?;
    let n_samples = samples.len();
    let audio_tensor = Tensor::from_vec(samples, (1, 1, n_samples), &xn::CPU)?;
    let cond = encoder.encode_audio(&audio_tensor)?;
    let cond_frames = cond.dim(1usize)?;

    let (mut pcm, gen_frames) = synthesize_from_tensor(
        &model,
        &cond,
        cond_frames,
        text,
        rng_cfg.seed,
        temp,
        rng_cfg,
    )?;
    let (pk_in, pk_out, gr_db) =
        polish_playback_segment_with_profile(&mut pcm, SAMPLE_RATE, master_profile)?;
    let _ = write_wav_direct(Path::new(out_wav_path), &pcm)?;
    println!(
        "PASS [raw/{}/{}/{}]: {out_wav_path} | ref={ref_wav_path} ({cond_frames}f) | \
         T={temp:.2} | gen={gen_frames}f | pk {pk_in:.2}->{pk_out:.2} GR={gr_db:+.1}dB",
        spec.label,
        quant.as_str(),
        master_profile.as_str()
    );
    Ok(())
}

/// Synthesizes speech from an 11-axis `0..=255` emotion slider vector.
///
/// # Errors
///
/// Returns an error if skin loading, model loading, synthesis, or WAV writing fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
pub fn cmd_speak(
    spec: &ModelSpec,
    out_wav_path: &str,
    text: &str,
    sliders: &[u8; IN_DIM],
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_speak_impl::<CpuF32>(
            spec,
            out_wav_path,
            text,
            sliders,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
        QuantMode::Q80 => cmd_speak_impl::<CpuQ80>(
            spec,
            out_wav_path,
            text,
            sliders,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
fn cmd_speak_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    out_wav_path: &str,
    text: &str,
    sliders: &[u8; IN_DIM],
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    let skin = LoadedSkin::load(spec)?;
    skin.ensure_modes_ready(steer_mode, hybrid_cfg)?;
    let model = load_tts_only::<Q>(spec)?;
    let steered = if hybrid_cfg.mode == HybridMode::NudgeOnly {
        skin.steer_by_sliders(&[0u8; IN_DIM], mix_gain, SteerMode::Bures)?
    } else {
        skin.steer_by_sliders(sliders, mix_gain, steer_mode)?
    };
    let mood_vec_owned = if hybrid_cfg.mode.uses_head_b() {
        Some(skin.predict_head_b_mood(sliders)?)
    } else {
        None
    };
    let alpha_weights: Vec<(&str, f32)> = sliders
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > 0)
        .map(|(i, &v)| (EMOTION_AXES[i], f32::from(v)))
        .collect();
    let eff_alpha =
        (hybrid_cfg.alpha * blend_hybrid_alpha_scale(&alpha_weights)).clamp(ALPHA_MIN, ALPHA_MAX);
    let active_nudge = mood_vec_owned.as_deref().map(|mv| ActiveHiddenNudge {
        mood_vec: mv,
        alpha: eff_alpha,
        gamma_l: hybrid_cfg.gamma,
        layer_idx: hybrid_cfg.hook_layer,
        profile: skin.model_profile,
    });
    let eff_temp = temp_override.unwrap_or_else(|| emotion_default_temp(&steered.primary_axis));
    let cond_tensor = Tensor::from_vec(
        steered.cond_vec,
        (1, steered.cond_frames, skin.emb_dim),
        model.device(),
    )?;

    let (mut pcm, gen_frames) = synthesize_from_tensor_with_nudge(
        &model,
        &cond_tensor,
        steered.cond_frames,
        text,
        rng_cfg.seed,
        eff_temp,
        rng_cfg,
        active_nudge.as_ref(),
    )?;
    let (pk_in, pk_out, gr_db) =
        polish_playback_segment_with_profile(&mut pcm, SAMPLE_RATE, master_profile)?;
    let _ = write_wav_direct(Path::new(out_wav_path), &pcm)?;
    println!(
        "PASS [mix/{}/{}/{}/{}/{}]: {out_wav_path} | [{}] -> {} ({}) | T={eff_temp:.2} | \
         gen={gen_frames}f | pk {pk_in:.2}->{pk_out:.2} GR={gr_db:+.1}dB",
        spec.label,
        quant.as_str(),
        steer_mode.as_str(),
        hybrid_cfg.mode.as_str(),
        master_profile.as_str(),
        steered.mix_summary,
        steered.anchor_bucket,
        steered.anchor_id
    );
    Ok(())
}

/// Exports a pre-prompted Pocket TTS KV-cache voice state to a `.safetensors` file.
///
/// # Errors
///
/// Returns an error if skin loading, model loading, prompting, or serialization fails.
pub fn cmd_synth(
    spec: &ModelSpec,
    out_voice_path: &str,
    sliders: &[u8; IN_DIM],
    mix_gain: f32,
    steer_mode: SteerMode,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => {
            cmd_synth_impl::<CpuF32>(spec, out_voice_path, sliders, mix_gain, steer_mode, quant)
        }
        QuantMode::Q80 => {
            cmd_synth_impl::<CpuQ80>(spec, out_voice_path, sliders, mix_gain, steer_mode, quant)
        }
    }
}

fn cmd_synth_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    out_voice_path: &str,
    sliders: &[u8; IN_DIM],
    mix_gain: f32,
    steer_mode: SteerMode,
    quant: QuantMode,
) -> Result<()> {
    let skin = LoadedSkin::load(spec)?;
    let model = load_tts_only::<Q>(spec)?;
    let steered = skin.steer_by_sliders(sliders, mix_gain, steer_mode)?;

    let cond_tensor = Tensor::from_vec(
        steered.cond_vec,
        (1, steered.cond_frames, skin.emb_dim),
        model.device(),
    )?;
    let mut state = model.init_flow_lm_state(1, model.voice_prompt_len(steered.cond_frames))?;
    model.prompt_audio(&mut state, &cond_tensor)?;

    let mut out_tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (i, layer) in state
        .flow_lm_state
        .transformer_state
        .layer_states
        .iter()
        .enumerate()
    {
        let LayerAttentionState::FlowLm(attn) = layer else {
            bail!("Layer {i} missing FlowLm attention state");
        };
        let (b, _, h, d) = attn.k_cache.dims4()?;
        let t = attn.current_end;
        let used_elems = b * t * h * d;
        let mut bytes = Vec::with_capacity(2 * used_elems * 4);
        for cache in [&attn.k_cache, &attn.v_cache] {
            let vals = cache.to_vec()?;
            bytes.extend(
                vals[..used_elems]
                    .iter()
                    .flat_map(|v| v.to_f32().to_le_bytes()),
            );
        }
        let module = format!("transformer.layers.{i}.self_attn");
        out_tensors.push((
            format!("{module}/cache"),
            Dtype::F32,
            vec![2, b, t, h, d],
            bytes,
        ));
        let offset: Vec<u8> = (0..b).flat_map(|_| (t as i64).to_le_bytes()).collect();
        out_tensors.push((format!("{module}/offset"), Dtype::I64, vec![b], offset));
    }

    let views: Vec<(String, TensorView<'_>)> = out_tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            Ok((name.clone(), TensorView::new(*dtype, shape.clone(), bytes)?))
        })
        .collect::<Result<Vec<_>>>()?;

    serialize_to_file(views, None, Path::new(out_voice_path))?;
    println!(
        "PASS [synth/{}/{}/{}]: {out_voice_path} | [{}] -> {} ({})",
        spec.label,
        quant.as_str(),
        steer_mode.as_str(),
        steered.mix_summary,
        steered.anchor_bucket,
        steered.anchor_id
    );
    Ok(())
}

/// Renders all four evaluation suites (carrier, expressive, multi-tag stream,
/// and mixed emotions) into `demos_<profile>/<model>/`.
///
/// # Errors
///
/// Returns an error if skin/model loading fails or any demo clip fails to render.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
pub fn cmd_demo_all(
    spec: &ModelSpec,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_demo_all_impl::<CpuF32>(
            spec,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
        QuantMode::Q80 => cmd_demo_all_impl::<CpuQ80>(
            spec,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit CLI synthesis parameters"
)]
fn cmd_demo_all_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    let skin = LoadedSkin::load(spec)?;
    println!(
        "Loading {} {} ({} anchors, quant={}, steer={}, hybrid={}, master={}, \
         mix_gain={mix_gain:.2}, temp={})...",
        spec.profile_name(),
        spec.label,
        skin.anchors.len(),
        quant.as_str(),
        steer_mode.as_str(),
        hybrid_cfg.mode.as_str(),
        master_profile.as_str(),
        temp_override.map_or_else(|| "per-emotion".to_string(), |t| format!("{t:.2}"))
    );
    let model = load_tts_only::<Q>(spec)?;
    let mut cache = PromptCache::<Q>::new();

    let demo_dir = spec.demo_dir();
    let root = Path::new(&demo_dir).join(spec.label);
    let carrier_dir = root.join("carrier");
    let expressive_dir = root.join("expressive");
    let mixes_dir = root.join("mixes");
    std::fs::create_dir_all(&carrier_dir)?;
    std::fs::create_dir_all(&expressive_dir)?;
    std::fs::create_dir_all(&mixes_dir)?;

    let mut passed = 0usize;
    let mut failed = 0usize;

    let carrier_text = "Both configuration files match the schema on disk.";
    println!("\n--- Evaluation Set A: Identical Carrier Sentence ---");
    for (idx, axis) in EMOTION_AXES.iter().enumerate() {
        let pct = if *axis == "neutral" { 55 } else { 85 };
        let out_name = format!("{:02}_{axis}.wav", idx + 1);
        let tagged = format!("[<{axis} {pct}%> \"{carrier_text}\"]");
        match synth_tagged_stream(
            &model,
            &skin,
            &mut cache,
            &tagged,
            &carrier_dir.join(&out_name),
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
        ) {
            Ok(()) => passed += 1,
            Err(e) => {
                println!("  FAIL | {out_name} | {e:#}");
                failed += 1;
            }
        }
    }

    let expressive_cases = [
        (
            "01_neutral.wav",
            "[<neutral 55%> \"The build finished cleanly and all unit tests passed.\"]",
        ),
        (
            "02_happy.wav",
            "[<happy 80%> \"That worked on the very first run, every single check passed.\"]",
        ),
        (
            "03_curious.wav",
            "[<curious 60%> \"Hold on, did that checksum really change all by itself?\"]",
        ),
        (
            "04_sad.wav",
            "[<sad 85%> \"I am really sorry, the backup archive did not survive the crash.\"]",
        ),
        (
            "05_angry.wav",
            "[<angry 90%> \"Stop everything. That script is overwriting \
             the live directory right now.\"]",
        ),
        (
            "06_skeptical.wav",
            "[<skeptical 80%> \"There is no chance that passed without \
             skipping half the assertions.\"]",
        ),
        (
            "07_sarcastic.wav",
            "[<sarcastic 90%> \"Oh, bravo. Truly a masterclass in pretending \
             race conditions do not exist.\"]",
        ),
    ];
    println!("\n--- Evaluation Set B: Expressive Lines ---");
    for (out_name, tagged) in expressive_cases {
        match synth_tagged_stream(
            &model,
            &skin,
            &mut cache,
            tagged,
            &expressive_dir.join(out_name),
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
        ) {
            Ok(()) => passed += 1,
            Err(e) => {
                println!("  FAIL | {out_name} | {e:#}");
                failed += 1;
            }
        }
    }

    println!("\n--- Evaluation Set C: Multi-Tag LLM Dialogue Stream ---");
    let stream_demo = "\
        [<happy 60%> \"Hi, how are you? Everything synced up cleanly.\"] \
        [<curious 55%> \"Wait a second, did that checksum just change on its own?\"] \
        [<sarcastic 85%> \"Oh, wonderful. Skipping the safety check worked out so well for you.\"] \
        [<angry 85%> \"Shut it down now before it overwrites the last clean backup.\"]";
    match synth_tagged_stream(
        &model,
        &skin,
        &mut cache,
        stream_demo,
        &root.join("00_llm_tag_stream_demo.wav"),
        mix_gain,
        steer_mode,
        hybrid_cfg,
        master_profile,
        temp_override,
        rng_cfg,
    ) {
        Ok(()) => passed += 1,
        Err(e) => {
            println!("  FAIL | 00_llm_tag_stream_demo.wav | {e:#}");
            failed += 1;
        }
    }

    let mix_cases = [
        (
            "01_sarcastic_amused.wav",
            "[<sarcastic 70%, amused 30%> \"Sure, let's call it a feature \
             and hope nobody checks the logs.\"]",
        ),
        (
            "02_angry_skeptical.wav",
            "[<angry 65%, skeptical 35%> \"You really expect me to believe \
             that overwrote itself by accident?\"]",
        ),
        (
            "03_happy_empathetic.wav",
            "[<happy 60%, empathetic 40%> \"Hey, you actually pulled it off. \
             Take a breath and enjoy the win.\"]",
        ),
    ];
    println!(
        "\n--- Evaluation Set D: Emotion Mixes ({}) ---",
        steer_mode.as_str()
    );
    for (out_name, tagged) in mix_cases {
        match synth_tagged_stream(
            &model,
            &skin,
            &mut cache,
            tagged,
            &mixes_dir.join(out_name),
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
        ) {
            Ok(()) => passed += 1,
            Err(e) => {
                println!("  FAIL | {out_name} | {e:#}");
                failed += 1;
            }
        }
    }

    println!(
        "\nBatch complete: {passed} passed, {failed} failed \
         (cache hits={}, misses={}). Output: {}\\",
        cache.hits,
        cache.misses,
        root.display()
    );
    if failed > 0 {
        bail!("{failed} demo(s) failed");
    }
    Ok(())
}

/// Runs an A/B comparison across all available model skins (`100m`, `100m-v2`,
/// `100m-rl`, `18m-base`, `18m-refl`) for the active profile using identical
/// benchmark scripts, writing WAVs to `profiles/<profile>/demos/ab/<model>/`
/// and printing a timing/RTF summary table.
///
/// # Errors
///
/// Returns an error if no skins exist for the active profile or if synthesis fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit A/B comparison parameters"
)]
pub fn cmd_demo_ab(
    spec: &ModelSpec,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_mode: HybridMode,
    hybrid_alpha: f32,
    hook_layer_override: Option<usize>,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_demo_ab_impl::<CpuF32>(
            spec,
            mix_gain,
            steer_mode,
            hybrid_mode,
            hybrid_alpha,
            hook_layer_override,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
        QuantMode::Q80 => cmd_demo_ab_impl::<CpuQ80>(
            spec,
            mix_gain,
            steer_mode,
            hybrid_mode,
            hybrid_alpha,
            hook_layer_override,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit A/B comparison parameters"
)]
fn cmd_demo_ab_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_mode: HybridMode,
    hybrid_alpha: f32,
    hook_layer_override: Option<usize>,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    let ab_cases: [(&str, &str); 4] = [
        (
            "01_neutral",
            concat!(
                r#"[<neutral 50%> "The build finished cleanly and every single "#,
                r#"check passed on the first run."]"#,
            ),
        ),
        (
            "02_excited_angry_pitch_check",
            concat!(
                r#"[<excited 65%> "Wait, it actually worked on the very first compile!"] "#,
                r#"[<angry 65%> "Now nobody touch that config file until we save a snapshot."]"#,
            ),
        ),
        (
            "03_mixed_sarcastic_amused",
            concat!(
                r#"[<sarcastic 70%, amused 30%> "Sure, let us pretend that code "#,
                r#"shipped itself without any human intervention."]"#,
            ),
        ),
        (
            "04_story_stream",
            concat!(
                r#"[<neutral 50%> "Clara stood at the edge of the orchard."] "#,
                r#"[<sad 70%, empathetic 30%> "The frost had ruined most of the harvest."] "#,
                r#"[<curious 60%, neutral 40%> "Then her fingers brushed a brass box "#,
                r#"beneath the roots."] "#,
                r#"[<empathetic 70%, excited 30%> "With renewed hope, she gathered "#,
                r#"the seeds and ran inside."]"#,
            ),
        ),
    ];

    let profile = spec.profile_name();
    let demo_root = spec.demo_dir();
    let mut rows: Vec<(String, u128, f64, f64, usize, usize)> = Vec::new();

    println!(
        "=== Model A/B Demo (profile={profile}, quant={}, steer={}, hybrid={}, \
         master={}, mix_gain={mix_gain:.2}) ===",
        quant.as_str(),
        steer_mode.as_str(),
        hybrid_mode.as_str(),
        master_profile.as_str()
    );

    for model_name in ALL_MODELS {
        let model_spec = ModelSpec::from_name_and_profile(model_name, profile)?;
        let skin_path = model_spec.skin_file();
        if !Path::new(&skin_path).exists() {
            println!(
                "SKIP [{model_name}]: {skin_path} not found \
                 (build with `extract --profile {profile} --tts-model {model_name}`)."
            );
            continue;
        }

        println!("\n--- Running {model_name} ({skin_path}) ---");
        let model_profile = ModelProfile::for_kind(model_spec.kind);
        let hybrid_cfg = HybridRuntimeConfig::build(
            &model_profile,
            hybrid_mode,
            hybrid_alpha,
            hook_layer_override,
        )?;
        let skin = LoadedSkin::load(&model_spec)?;
        let model = load_tts_only::<Q>(&model_spec)?;
        let mut cache = PromptCache::<Q>::new();
        let out_dir = Path::new(&demo_root).join("ab").join(model_spec.label);
        std::fs::create_dir_all(&out_dir)?;

        let mut total_ms = 0u128;
        let mut total_audio_sec = 0.0f64;

        for (name, script) in ab_cases {
            let t0 = std::time::Instant::now();
            let (pcm, _segs) = synth_tagged_to_pcm(
                &model,
                &skin,
                &mut cache,
                script,
                mix_gain,
                steer_mode,
                hybrid_cfg,
                master_profile,
                temp_override,
                rng_cfg,
            )?;
            let elapsed_ms = t0.elapsed().as_millis();
            total_ms += elapsed_ms;
            total_audio_sec += pcm.len() as f64 / SAMPLE_RATE as f64;
            let out_wav = out_dir.join(format!("{name}.wav"));
            let pk = write_wav_direct(&out_wav, &pcm)?;
            println!("  -> {} ({elapsed_ms}ms, peak={pk:.3})", out_wav.display());
        }

        let rtf = if total_audio_sec > 0.0 {
            (total_ms as f64 / 1000.0) / total_audio_sec
        } else {
            0.0
        };
        rows.push((
            model_spec.label.to_string(),
            total_ms,
            total_audio_sec,
            rtf,
            cache.hits,
            cache.misses,
        ));
    }

    if rows.is_empty() {
        bail!("No skins found for profile '{profile}'. Run `extract --profile {profile}` first.");
    }

    println!("\n=== A/B Summary (outputs in {demo_root}/ab/<model>/) ===");
    println!(
        "{:<10} {:>10} {:>10} {:>8} {:>12}",
        "Model", "Render ms", "Audio sec", "RTF", "Cache H/M"
    );
    for (label, ms, sec, rtf, hits, misses) in rows {
        println!("{label:<10} {ms:>10} {sec:>10.2} {rtf:>8.2}x {hits:>6}/{misses:<5}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::RngBackend;
    use crate::config::ModelKind;
    use crate::hybrid::ALPHA_NOMINAL;

    #[test]
    fn batch_job_deserializes_minimal_and_full_overrides() {
        let model_profile = ModelProfile::for_kind(ModelKind::V2100M);
        let default_hybrid =
            HybridRuntimeConfig::build(&model_profile, HybridMode::SeedOnly, ALPHA_NOMINAL, None)
                .unwrap();
        let default_rng = RngConfig {
            backend: RngBackend::Pcg32,
            seed: 42,
            noise_clamp: 0.0,
            spherical_max_norm: 7.2,
        };

        let minimal: BatchJob =
            serde_json::from_str(r#"{"out_wav":"a.wav","tagged_text":"[<neutral 50%> \"Hi.\"]"}"#)
                .unwrap();
        let resolved_min = resolve_batch_job(
            minimal,
            1,
            &model_profile,
            1.0,
            SteerMode::Bures,
            default_hybrid,
            MasterProfile::RawClone,
            Some(0.35),
            default_rng,
        )
        .unwrap();
        assert_eq!(resolved_min.out_wav, PathBuf::from("a.wav"));
        assert_eq!(resolved_min.mix_gain, 1.0);
        assert_eq!(resolved_min.steer_mode, SteerMode::Bures);
        assert_eq!(resolved_min.hybrid_cfg.mode, HybridMode::SeedOnly);
        assert_eq!(resolved_min.master_profile, MasterProfile::RawClone);
        assert_eq!(resolved_min.temp, Some(0.35));
        assert_eq!(resolved_min.rng_cfg.seed, 42);

        let full: BatchJob = serde_json::from_str(concat!(
            r#"{"out_wav":"dir/b.wav","tagged_text":"[<happy 80%> \"Yes!\"]","#,
            r#""mix_gain":1.25,"steer_mode":"adain","hybrid_mode":"dual-hybrid","#,
            r#""hybrid_alpha":0.45,"hook_layer":3,"master_profile":"post-gen-tts","#,
            r#""temp":0.5,"seed":99}"#,
        ))
        .unwrap();
        let resolved_full = resolve_batch_job(
            full,
            2,
            &model_profile,
            1.0,
            SteerMode::Bures,
            default_hybrid,
            MasterProfile::RawClone,
            Some(0.35),
            default_rng,
        )
        .unwrap();
        assert_eq!(resolved_full.out_wav, PathBuf::from("dir/b.wav"));
        assert_eq!(resolved_full.mix_gain, 1.25);
        assert_eq!(resolved_full.steer_mode, SteerMode::Adain);
        assert_eq!(resolved_full.hybrid_cfg.mode, HybridMode::DualHybrid);
        assert!((resolved_full.hybrid_cfg.alpha - 0.45).abs() < 1e-6);
        assert_eq!(resolved_full.hybrid_cfg.hook_layer, 3);
        assert_eq!(resolved_full.master_profile, MasterProfile::PostGenTts);
        assert_eq!(resolved_full.temp, Some(0.5));
        assert_eq!(resolved_full.rng_cfg.seed, 99);
    }
}
