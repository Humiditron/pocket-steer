/*
######################################################
||                                                  ||
||  File:       synth.rs                            ||
||  Abstract:   Flow LM synthesis & tagged streams. ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Core Pocket TTS flow-matching synthesis loop and multi-segment tagged
//! dialogue rendering.

use std::path::Path;
use std::time::Instant;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use ptts::tts_model::TTSModel;
use ptts::tts_model::TTSState;
use xn::BackendQ;
use xn::Tensor;

use crate::assets::CpuNoiseRng;
use crate::assets::RngConfig;
use crate::audio::MasterProfile;
use crate::audio::polish_playback_segment_with_profile;
use crate::audio::write_wav_direct;
use crate::config::SAMPLE_RATE;
use crate::config::blend_hybrid_alpha_scale;
use crate::config::blend_mood_pause_ms;
use crate::config::emotion_default_temp;
use crate::hybrid::ALPHA_MAX;
use crate::hybrid::ALPHA_MIN;
use crate::hybrid::ActiveHiddenNudge;
use crate::hybrid::HybridMode;
use crate::hybrid::HybridRuntimeConfig;
use crate::hybrid::apply_hidden_hook;
use crate::hybrid::step_envelope;
use crate::skin::LoadedSkin;
use crate::skin::PromptCache;
use crate::skin::SteerMode;
use crate::skin::mix_to_sliders;
use crate::tags::ClauseBreak;
use crate::tags::EmotionWeight;
use crate::tags::canonical_emotion;
use crate::tags::parse_tagged_stream;
use crate::tags::prepare_text_for_tts;
use crate::tags::split_inner_clauses;

/// Maximum queued Mimi latents decoded together in one batched call.
pub const MIMI_DECODE_BATCH: usize = 16;
const LATENT_QUEUE_CAP: usize = 32;

/// Clones a primed Flow LM KV-cache state into a fresh buffer sized for `seq_budget`.
///
/// # Errors
///
/// Returns an error if the filled prefix exceeds `seq_budget` or tensor allocation fails.
pub fn clone_tts_state_with_budget<Q: BackendQ>(
    primed: &TTSState<Q>,
    seq_budget: usize,
) -> Result<TTSState<Q>> {
    let transformer_state = primed
        .flow_lm_state
        .transformer_state
        .with_seq_budget(seq_budget)?;
    Ok(TTSState {
        flow_lm_state: ptts::flow_lm::FlowLMState::new(
            transformer_state,
            primed.flow_lm_state.conditions.clone(),
        ),
    })
}

/// Smooth onset temperature ramp over the first four 80 ms decode frames
/// (`0.50 -> 0.70 -> 0.85 -> 0.95 -> 1.00`) to prevent word-start pops or
/// stutters without flattening body expressiveness.
pub const fn temp_onset_envelope(step: usize) -> f32 {
    match step {
        0 => 0.50,
        1 => 0.70,
        2 => 0.85,
        3 => 0.95,
        _ => 1.00,
    }
}

/// Synthesizes raw mono 24 kHz PCM audio from a conditioning tensor and text.
///
/// Returns `(pcm_samples, generated_latent_frames)`.
///
/// # Errors
///
/// Returns an error if text preparation, tokenization, flow generation, or
/// Mimi decoding fails.
pub fn synthesize_from_tensor<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    model: &TTSModel<Q>,
    cond_tensor: &Tensor<f32, xn::CpuDevice>,
    cond_frames: usize,
    text: &str,
    seed: u64,
    temperature: f32,
    rng_cfg: RngConfig,
) -> Result<(Vec<f32>, usize)> {
    synthesize_from_tensor_with_nudge(
        model,
        cond_tensor,
        cond_frames,
        text,
        seed,
        temperature,
        rng_cfg,
        None,
    )
}

/// Synthesizes raw mono 24 kHz PCM audio with an optional `SPEC-TTS-HYBRID-001`
/// Head B Flow LM middle-layer hidden-state nudge.
///
/// Returns `(pcm_samples, generated_latent_frames)`.
///
/// # Errors
///
/// Returns an error if text preparation, tokenization, flow generation, hook
/// validation, or Mimi decoding fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit synthesis parameters avoid wrapper indirection"
)]
pub fn synthesize_from_tensor_with_nudge<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    model: &TTSModel<Q>,
    cond_tensor: &Tensor<f32, xn::CpuDevice>,
    cond_frames: usize,
    text: &str,
    seed: u64,
    temperature: f32,
    rng_cfg: RngConfig,
    nudge: Option<&ActiveHiddenNudge<'_>>,
) -> Result<(Vec<f32>, usize)> {
    let mut primed_state = model.init_flow_lm_state(1, model.voice_prompt_len(cond_frames))?;
    model.prompt_audio(&mut primed_state, cond_tensor)?;
    synthesize_from_primed_state_with_nudge(
        model,
        &primed_state,
        cond_frames,
        text,
        seed,
        temperature,
        rng_cfg,
        nudge,
    )
}

/// Synthesizes raw mono 24 kHz PCM audio from a cached primed Flow LM KV state,
/// pipelining Flow LM generation and batched Mimi decoding across two threads.
///
/// Returns `(pcm_samples, generated_latent_frames)`.
///
/// # Errors
///
/// Returns an error if text preparation, KV cloning, flow generation, hook
/// validation, or Mimi decoding fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit synthesis parameters avoid wrapper indirection"
)]
pub fn synthesize_from_primed_state_with_nudge<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    model: &TTSModel<Q>,
    primed_state: &TTSState<Q>,
    cond_frames: usize,
    text: &str,
    seed: u64,
    temperature: f32,
    rng_cfg: RngConfig,
    nudge: Option<&ActiveHiddenNudge<'_>>,
) -> Result<(Vec<f32>, usize)> {
    let (prepared, frames_after_eos) = prepare_text_for_tts(text)?;
    let tokens = model.flow_lm.conditioner.tokenize(&prepared)?;
    let max_gen_frames = ptts::plan::frame_budget(tokens.len(), 12.5).max(40);

    let budget = model.voice_prompt_len(cond_frames) + tokens.len() + max_gen_frames + 4;
    let mut state = clone_tts_state_with_budget(primed_state, budget)?;
    model.prompt_text(&mut state, &tokens)?;

    let mut rng = CpuNoiseRng::new(seed, temperature * temp_onset_envelope(0), rng_cfg);
    let mut eos_policy = ptts::plan::EosPolicy::new(frames_after_eos);
    let mut prev_lat: Option<Tensor<f32, xn::CpuDevice>> = None;
    let mut gen_frames = 0usize;

    let pcm = std::thread::scope(|scope| -> Result<Vec<f32>> {
        let (lat_tx, lat_rx) =
            std::sync::mpsc::sync_channel::<Tensor<f32, xn::CpuDevice>>(LATENT_QUEUE_CAP);

        let decode_handle = scope.spawn(move || -> Result<Vec<f32>> {
            let mut mimi_state = model.init_mimi_state(1)?;
            let mut out_pcm = Vec::with_capacity(max_gen_frames * 1920);
            let fade_len = SAMPLE_RATE / 200;
            let mut fade_in = true;

            while let Ok(first) = lat_rx.recv() {
                let mut batch = Vec::with_capacity(MIMI_DECODE_BATCH);
                batch.push(first);
                while batch.len() < MIMI_DECODE_BATCH {
                    match lat_rx.try_recv() {
                        Ok(next) => batch.push(next),
                        Err(_) => break,
                    }
                }
                let batched = if batch.len() == 1 {
                    batch.pop().context("decode batch unexpectedly empty")?
                } else {
                    let refs: Vec<&Tensor<f32, xn::CpuDevice>> = batch.iter().collect();
                    Tensor::cat(&refs, 1)?
                };
                let mut chunk = model.decode_latent(&batched, &mut mimi_state)?.to_vec()?;
                if fade_in {
                    let n = fade_len.min(chunk.len());
                    let denom = fade_len.saturating_sub(1).max(1) as f32;
                    for (i, sample) in chunk[..n].iter_mut().enumerate() {
                        *sample *= i as f32 / denom;
                    }
                    fade_in = false;
                }
                out_pcm.extend_from_slice(&chunk);
            }
            Ok(out_pcm)
        });

        let flow_res = (|| -> Result<()> {
            for step in 0..max_gen_frames {
                let step_temp = if eos_policy.saw_eos() {
                    0.0
                } else {
                    temperature * temp_onset_envelope(step)
                };
                rng.set_temperature(step_temp);
                let input = match prev_lat.as_ref() {
                    None => ptts::flow_lm::StepInput::Bos { batch: 1 },
                    Some(lat) => ptts::flow_lm::StepInput::Latent(lat),
                };
                let active_step_nudge = if eos_policy.saw_eos() { None } else { nudge };
                let (lat, is_eos) = if let Some(active) = active_step_nudge {
                    let step_alpha =
                        (active.alpha * step_envelope(step)).clamp(ALPHA_MIN, ALPHA_MAX);
                    model.generate_step_with_hook(&mut state, input, &mut rng, |layer_idx, h| {
                        if layer_idx == active.layer_idx {
                            let shape = h.dims().to_vec();
                            let mut vals = h.to_vec()?;
                            apply_hidden_hook(
                                &mut vals,
                                active.mood_vec,
                                step_alpha,
                                active.gamma_l,
                                layer_idx,
                                &active.profile,
                            )
                            .map_err(|e| xn::Error::wrap(std::io::Error::other(e.to_string())))?;
                            Tensor::from_vec(vals, shape, h.device())
                        } else {
                            Ok(h)
                        }
                    })?
                } else {
                    model.generate_step(&mut state, input, &mut rng)?
                };
                let gated_eos = is_eos && step >= 4;
                gen_frames += 1;
                if lat_tx.send(lat.clone()).is_err() {
                    break;
                }
                prev_lat = Some(lat);
                if eos_policy.should_stop(gated_eos) {
                    break;
                }
                if eos_policy.saw_eos() {
                    // Mute Flow LM sampling noise on post-EOS release frames so final unvoiced
                    // stop bursts (/k/, /t/, /p/) finish cleanly without ghost syllables.
                    rng.set_temperature(0.0);
                }
            }
            Ok(())
        })();

        drop(lat_tx);
        let decoded = decode_handle
            .join()
            .map_err(|_| anyhow::anyhow!("Mimi decoder worker thread panicked"))?;
        flow_res?;
        decoded
    })?;

    if gen_frames == 0 || pcm.is_empty() {
        bail!("Flow LM generated 0 latent frames");
    }

    Ok((pcm, gen_frames))
}

/// Measured live speaking-pace, voiced duration, and internal-silence metrics from a synthesized clause.
struct ClauseTiming {
    ms_per_word: f32,
    voiced_s: f32,
    internal_gap_ms: Option<f32>,
}

/// Rolling 1-pole IIR (EMA) pace tracker that locks inner-sentence (comma, semicolon,
/// sentence) and inter-segment pauses directly to the generated audio's live speaking
/// tempo, internal micro-silences, and clause breath load.
struct PaceTracker {
    pace_ema_ms: f32,
    gap_ema_ms: f32,
    alpha: f32,
}

impl PaceTracker {
    const TRIM_KEPT_MS: f32 = 45.0; // 35 ms trimmed tail hangover + natural Mimi onset

    fn new() -> Self {
        Self {
            pace_ema_ms: 280.0,
            gap_ema_ms: 140.0,
            alpha: 0.35,
        }
    }

    fn update(&mut self, timing: &ClauseTiming) {
        self.pace_ema_ms = self.alpha * timing.ms_per_word + (1.0 - self.alpha) * self.pace_ema_ms;
        if let Some(gap_ms) = timing.internal_gap_ms {
            let clamped = gap_ms.clamp(60.0, 400.0);
            self.gap_ema_ms = self.alpha * clamped + (1.0 - self.alpha) * self.gap_ema_ms;
        }
    }

    fn rhythm_beat_ms(&self) -> f32 {
        0.70 * self.pace_ema_ms + 0.30 * (self.gap_ema_ms * 1.8)
    }

    /// RC breath-load scale derived from how long the voice just spoke without pausing:
    /// short clauses stay crisp (~0.95x), long clauses breathe out (~1.15x).
    fn breath_scale(voiced_s: f32) -> f32 {
        0.85 + 0.35 * (1.0 - (-voiced_s.max(0.0) / 1.8).exp())
    }

    fn env_ms(name: &str) -> Option<f32> {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
    }

    /// Exact silence to insert after a trimmed clause break so total voiced-to-voiced
    /// gap matches the live speaking pace and breath load (or `EMOTION_PAUSE_*_MS` override).
    fn inner_pause_ms(&self, brk: ClauseBreak, voiced_s: f32) -> usize {
        let beat = self.rhythm_beat_ms() * Self::breath_scale(voiced_s);
        let target_total = match brk {
            ClauseBreak::Sentence => Self::env_ms("EMOTION_PAUSE_SENTENCE_MS")
                .unwrap_or((1.50 * beat).clamp(280.0, 520.0)),
            ClauseBreak::End => return 0,
        };
        (target_total - Self::TRIM_KEPT_MS).max(40.0).round() as usize
    }

    /// Exact silence to insert between `[<...>]` segments, scaling live pace and breath
    /// load by the active emotion mood ratio (or `EMOTION_PAUSE_SEGMENT_MS` override).
    fn segment_pause_ms(&self, pause_weights: &[(&str, f32)], seg_voiced_s: f32) -> usize {
        let beat = self.rhythm_beat_ms() * Self::breath_scale(seg_voiced_s);
        let mood_ratio = (blend_mood_pause_ms(pause_weights) as f32 / 260.0).clamp(0.75, 1.25);
        let target_total = Self::env_ms("EMOTION_PAUSE_SEGMENT_MS")
            .unwrap_or((1.75 * beat * mood_ratio).clamp(300.0, 600.0));
        (target_total - Self::TRIM_KEPT_MS).max(80.0).round() as usize
    }
}

/// Runs a 10 ms RMS window over a synthesized clause to measure its live speaking rate
/// and internal micro-silences, and trims unpredictable leading/trailing dead air using
/// a sensitive `-46 dB` plosive-safe tail gate + 35 ms hangover so quiet final stops
/// (`/k/`, `/t/`, `/p/`) are never clipped.
fn analyze_and_trim_clause(pcm: &mut Vec<f32>, word_count: usize, trim_tail: bool) -> ClauseTiming {
    let win = (SAMPLE_RATE / 100).max(1); // 10 ms = 240 samples @ 24 kHz
    let n_frames = pcm.len() / win;
    if n_frames < 4 {
        return ClauseTiming {
            ms_per_word: 280.0,
            voiced_s: 0.5,
            internal_gap_ms: None,
        };
    }

    let mut db_frames = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let slice = &pcm[f * win..(f + 1) * win];
        let sum_sq: f32 = slice.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / win as f32 + 1e-12).sqrt();
        db_frames.push(20.0 * rms.log10());
    }

    let mut sorted_db = db_frames.clone();
    sorted_db.sort_by(|a, b| a.total_cmp(b));
    let p95_idx = ((sorted_db.len() - 1) * 95) / 100;
    let peak_db = sorted_db[p95_idx];
    let voiced_thresh_db = peak_db - 32.0;
    let tail_thresh_db = peak_db - 46.0;

    let first_voiced = db_frames.iter().position(|&d| d >= voiced_thresh_db);
    let last_voiced = db_frames.iter().rposition(|&d| d >= voiced_thresh_db);

    let (Some(first_v), Some(last_v)) = (first_voiced, last_voiced) else {
        return ClauseTiming {
            ms_per_word: 280.0,
            voiced_s: 0.5,
            internal_gap_ms: None,
        };
    };

    let mut voiced_frames = 0usize;
    let mut gap_sum_ms = 0.0_f32;
    let mut gap_count = 0usize;
    let mut run = 0usize;
    for &d in &db_frames[first_v..=last_v] {
        if d >= voiced_thresh_db {
            if run >= 3 {
                gap_sum_ms += (run * 10) as f32;
                gap_count += 1;
            }
            run = 0;
            voiced_frames += 1;
        } else {
            run += 1;
        }
    }

    let voiced_ms = (voiced_frames * 10) as f32;
    let ms_per_word = (voiced_ms / word_count.max(1) as f32).clamp(160.0, 520.0);
    let internal_gap_ms = (gap_count > 0).then(|| gap_sum_ms / gap_count as f32);

    // Keep Pocket TTS's native leading onset untouched (never slice initial /h/ or vowel onsets);
    // only trim unpredictable trailing EOS dead air past the -46 dB plosive-safe tail gate.
    if trim_tail {
        let last_audible = db_frames
            .iter()
            .rposition(|&d| d >= tail_thresh_db)
            .unwrap_or(last_v);
        let end_sample = ((last_audible + 1) * win + (SAMPLE_RATE * 35 / 1000)).min(pcm.len());
        if end_sample > win && end_sample < pcm.len() {
            pcm.truncate(end_sample);
            let fade_out = (SAMPLE_RATE * 10 / 1000).min(pcm.len());
            let start = pcm.len().saturating_sub(fade_out);
            for (k, sample) in pcm[start..].iter_mut().enumerate() {
                let t = k as f32 / (fade_out.saturating_sub(1).max(1) as f32);
                *sample *= 1.0 - t;
            }
        }
    }

    ClauseTiming {
        ms_per_word,
        voiced_s: voiced_ms / 1000.0,
        internal_gap_ms,
    }
}

/// Synthesizes a multi-segment tagged dialogue stream, invoking `on_segment`
/// immediately as each segment completes so live chat can start playing early.
///
/// # Errors
///
/// Returns an error if tag parsing, prompt caching, synthesis, or DSP polishing fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit synthesis parameters avoid wrapper indirection"
)]
pub fn synth_tagged_streaming<Q, F>(
    model: &TTSModel<Q>,
    skin: &LoadedSkin,
    cache: &mut PromptCache<Q>,
    tagged_text: &str,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    mut on_segment: F,
) -> Result<usize>
where
    Q: BackendQ<T = f32, B = xn::CpuDevice>,
    F: FnMut(Vec<f32>, usize),
{
    let segments = parse_tagged_stream(tagged_text)?;
    let mut pace = PaceTracker::new();

    for (idx, seg) in segments.iter().enumerate() {
        let t0 = Instant::now();
        let damped_mix: Vec<EmotionWeight>;
        let (prompt_mix, prompt_mix_gain) = if hybrid_cfg.mode == HybridMode::NudgeOnly {
            (&[][..], mix_gain)
        } else if hybrid_cfg.mode == HybridMode::DualHybrid && hybrid_cfg.bures_mix < 1.0 {
            let has_non_neutral = seg
                .mix
                .iter()
                .any(|e| e.percent > 0 && canonical_emotion(&e.emotion) != "neutral");
            if !has_non_neutral || hybrid_cfg.bures_mix <= 0.0 {
                (&[][..], mix_gain)
            } else {
                let b = hybrid_cfg.bures_mix;
                let mut m = Vec::with_capacity(seg.mix.len() + 1);
                // Keep neutral pinned inside the "mid" anchor tier (40..=74) and
                // >= any damped expressive weight so resolve_mix() always selects
                // neutral_mid as primary and runs true Bures transport.
                let mut max_exp: u8 = 0;
                for e in &seg.mix {
                    if e.percent == 0 || canonical_emotion(&e.emotion) == "neutral" {
                        continue;
                    }
                    let w = ((f32::from(e.percent) * b).round() as u8).clamp(1, 73);
                    max_exp = max_exp.max(w);
                    m.push(EmotionWeight {
                        emotion: e.emotion.clone(),
                        percent: w,
                    });
                }
                let neut_pct = ((1.0 - b) * 100.0).round() as u8;
                m.insert(
                    0,
                    EmotionWeight {
                        emotion: "neutral".to_string(),
                        percent: neut_pct.max(max_exp).clamp(40, 74),
                    },
                );
                damped_mix = m;
                (&damped_mix[..], 1.0)
            }
        } else {
            (&seg.mix[..], mix_gain)
        };
        let prompt_steer = if hybrid_cfg.mode == HybridMode::NudgeOnly {
            SteerMode::Bures
        } else {
            steer_mode
        };
        let (cached, is_hit) =
            cache.get_or_build(skin, model, prompt_mix, prompt_mix_gain, prompt_steer)?;

        let pause_weights: Vec<(&str, f32)> = seg
            .mix
            .iter()
            .filter(|e| e.percent > 0)
            .map(|e| (canonical_emotion(&e.emotion), f32::from(e.percent)))
            .collect();
        let mood_vec_owned = if hybrid_cfg.mode.uses_head_b() {
            let sliders = mix_to_sliders(&seg.mix);
            Some(skin.predict_head_b_mood(&sliders)?)
        } else {
            None
        };
        let axis_alpha_scale = blend_hybrid_alpha_scale(&pause_weights);
        let eff_alpha = (hybrid_cfg.alpha * axis_alpha_scale).clamp(ALPHA_MIN, ALPHA_MAX);
        let active_nudge = mood_vec_owned.as_deref().map(|mv| ActiveHiddenNudge {
            mood_vec: mv,
            alpha: eff_alpha,
            gamma_l: hybrid_cfg.gamma,
            layer_idx: hybrid_cfg.hook_layer,
            profile: skin.model_profile,
        });

        let eff_temp = temp_override.unwrap_or_else(|| emotion_default_temp(&cached.primary_axis));
        let clauses = split_inner_clauses(&seg.text);
        let mut seg_pcm: Vec<f32> = Vec::new();
        let mut total_gen_frames = 0usize;
        let mut last_clause_voiced_s = 1.0_f32;
        let mut clause_pauses_ms: Vec<usize> = Vec::new();
        for (c_idx, clause) in clauses.iter().enumerate() {
            let clause_seed = rng_cfg
                .seed
                .wrapping_add((idx as u64) * 31)
                .wrapping_add(c_idx as u64);
            let (mut clause_pcm, gen_frames) = synthesize_from_primed_state_with_nudge(
                model,
                &cached.primed_state,
                cached.frames,
                &clause.text,
                clause_seed,
                eff_temp,
                rng_cfg,
                active_nudge.as_ref(),
            )?;
            total_gen_frames += gen_frames;
            let trim_tail = (idx + 1 < segments.len()) || (clause.after_break != ClauseBreak::End);
            let timing = analyze_and_trim_clause(&mut clause_pcm, clause.word_count, trim_tail);
            pace.update(&timing);
            last_clause_voiced_s = timing.voiced_s;

            seg_pcm.extend_from_slice(&clause_pcm);
            if clause.after_break != ClauseBreak::End {
                let c_pause_ms = pace.inner_pause_ms(clause.after_break, timing.voiced_s);
                clause_pauses_ms.push(c_pause_ms);
                let pause_samples = (SAMPLE_RATE * c_pause_ms) / 1000;
                seg_pcm.extend(std::iter::repeat_n(0.0f32, pause_samples));
            }
        }
        let (pk_in, pk_out, gr_db) =
            polish_playback_segment_with_profile(&mut seg_pcm, SAMPLE_RATE, master_profile)?;
        let pause_ms = if idx + 1 < segments.len() {
            pace.segment_pause_ms(&pause_weights, last_clause_voiced_s)
        } else {
            0
        };
        let elapsed_ms = t0.elapsed().as_millis();
        let label = if hybrid_cfg.mode.uses_head_b() {
            format!(
                "{} [{}/L{} a={:.2}]",
                cached.mix_summary,
                hybrid_cfg.mode.as_str(),
                hybrid_cfg.hook_layer,
                eff_alpha
            )
        } else if cached.is_mixed {
            format!("{} [{}]", cached.mix_summary, steer_mode.as_str())
        } else {
            cached.anchor_bucket.clone()
        };
        let clause_note = if clause_pauses_ms.is_empty() {
            String::new()
        } else {
            let joined = clause_pauses_ms
                .iter()
                .map(|m| format!("{m}ms"))
                .collect::<Vec<_>>()
                .join(",");
            format!(" | inner={joined}")
        };
        println!(
            "  seg {:02} | {:<4} | {:<32} ({:<16}) | T={eff_temp:.2} | \
             gen={total_gen_frames:02}f ({elapsed_ms}ms) | pk {pk_in:.2}->{pk_out:.2} \
             GR={gr_db:+.1}dB | pace={:.0}ms/w{clause_note}",
            idx + 1,
            if is_hit { "HIT" } else { "MISS" },
            label,
            cached.anchor_id,
            pace.pace_ema_ms
        );
        on_segment(seg_pcm, pause_ms);
    }

    Ok(segments.len())
}

/// Synthesizes a multi-segment tagged dialogue stream into a single polished PCM buffer.
///
/// # Errors
///
/// Returns an error if tag parsing, prompt caching, synthesis, or DSP polishing fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit synthesis parameters avoid wrapper indirection"
)]
pub fn synth_tagged_to_pcm<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    model: &TTSModel<Q>,
    skin: &LoadedSkin,
    cache: &mut PromptCache<Q>,
    tagged_text: &str,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
) -> Result<(Vec<f32>, usize)> {
    let mut combined = Vec::new();
    let count = synth_tagged_streaming(
        model,
        skin,
        cache,
        tagged_text,
        mix_gain,
        steer_mode,
        hybrid_cfg,
        master_profile,
        temp_override,
        rng_cfg,
        |pcm, pause_ms| {
            combined.extend_from_slice(&pcm);
            if pause_ms > 0 {
                let pause_samples = (SAMPLE_RATE * pause_ms) / 1000;
                combined.extend(std::iter::repeat_n(0.0f32, pause_samples));
            }
        },
    )?;
    Ok((combined, count))
}

/// Synthesizes a tagged dialogue stream and writes the resulting 16-bit WAV file.
///
/// # Errors
///
/// Returns an error if synthesis or WAV writing fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit stream output parameters"
)]
pub fn synth_tagged_stream<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    model: &TTSModel<Q>,
    skin: &LoadedSkin,
    cache: &mut PromptCache<Q>,
    tagged_text: &str,
    out_wav: &Path,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
) -> Result<()> {
    let (pcm, seg_count) = synth_tagged_to_pcm(
        model,
        skin,
        cache,
        tagged_text,
        mix_gain,
        steer_mode,
        hybrid_cfg,
        master_profile,
        temp_override,
        rng_cfg,
    )?;
    let final_pk = write_wav_direct(out_wav, &pcm)?;
    println!(
        "PASS [tags/{}/{}/{}]: {} ({seg_count} seg, final_peak={final_pk:.3})",
        steer_mode.as_str(),
        hybrid_cfg.mode.as_str(),
        master_profile.as_str(),
        out_wav.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::temp_onset_envelope;

    #[test]
    fn temp_onset_envelope_ramps_smoothly_to_unity() {
        assert_eq!(temp_onset_envelope(0), 0.50);
        assert_eq!(temp_onset_envelope(1), 0.70);
        assert_eq!(temp_onset_envelope(2), 0.85);
        assert_eq!(temp_onset_envelope(3), 0.95);
        assert_eq!(temp_onset_envelope(4), 1.00);
        assert_eq!(temp_onset_envelope(40), 1.00);
    }
}
