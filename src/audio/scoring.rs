/*
######################################################
||                                                  ||
||  File:       scoring.rs                          ||
||  Abstract:   Anchor candidate quality scoring.   ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Acoustic scoring for automatic anchor selection and frame-budget trimming.

use crate::config::MAX_ANCHOR_FRAMES;
use crate::config::SAMPLE_RATE;

/// Scores a candidate WAV clip for anchor selection based on duration, peak
/// headroom, carrier penalty, and active-speech modulation stability.
pub fn score_anchor_candidate(samples: &[f32], is_carrier: bool) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let dur_sec = samples.len() as f32 / SAMPLE_RATE as f32;
    let dur_score = if dur_sec < 6.0 {
        (dur_sec / 6.0).clamp(0.15, 1.0)
    } else if dur_sec <= 10.0 {
        1.0
    } else {
        (1.0 - (dur_sec - 10.0) / 10.0).clamp(0.4, 1.0)
    };
    let peak = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    let clip_factor = if peak > 0.985 { 0.5 } else { 1.0 };
    let carrier_factor = if is_carrier { 0.6 } else { 1.0 };

    let frame = SAMPLE_RATE / 50;
    let mut frame_rms = Vec::with_capacity(samples.len() / frame + 1);
    for chunk in samples.chunks_exact(frame) {
        let r = (chunk.iter().map(|v| v * v).sum::<f32>() / frame as f32).sqrt();
        frame_rms.push(r);
    }
    let max_rms = frame_rms.iter().copied().fold(0.0f32, f32::max);
    let total_frames = frame_rms.len().max(1);
    let active: Vec<f32> = frame_rms
        .into_iter()
        .filter(|&r| r > max_rms * 0.1)
        .collect();
    if active.is_empty() {
        return 0.0;
    }
    let active_ratio = (active.len() as f32 / total_frames as f32).clamp(0.1, 1.0);
    let mean_rms = active.iter().sum::<f32>() / active.len() as f32;
    let var_rms = active
        .iter()
        .map(|r| (r - mean_rms) * (r - mean_rms))
        .sum::<f32>()
        / active.len() as f32;
    let mod_ratio = var_rms.sqrt() / mean_rms.max(1e-6);
    let burst_penalty = if mod_ratio > 0.65 { 0.45 } else { 1.0 };

    carrier_factor * clip_factor * burst_penalty * dur_score * active_ratio
}

/// Trims an encoded anchor to at most `MAX_ANCHOR_FRAMES` contiguously so Mimi's
/// causal/transformer latent trajectory is never spliced mid-clip.
pub fn trim_anchor_frames(flat: Vec<f32>, frames: usize, emb_dim: usize) -> (Vec<f32>, usize) {
    if frames <= MAX_ANCHOR_FRAMES {
        return (flat, frames);
    }
    (
        flat[..MAX_ANCHOR_FRAMES * emb_dim].to_vec(),
        MAX_ANCHOR_FRAMES,
    )
}
