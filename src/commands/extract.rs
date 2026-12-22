/*
######################################################
||                                                  ||
||  File:       extract.rs                          ||
||  Abstract:   Voice skin extraction & timbre lock.||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Encodes dataset WAVs with `MimiEnc`, selects the highest-scoring anchor per
//! emotion bucket (honoring `anchors.json`), optionally applies Riemannian
//! geodesic `--master` timbre pull, and writes the shippable voice skin.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use anyhow::bail;
use bytemuck::cast_slice;
use ptts::tts_model::MimiEnc;
use safetensors::serialize_to_file;
use safetensors::tensor::Dtype;
use safetensors::tensor::TensorView;
use xn::BackendQ;
use xn::Tensor;

use crate::assets::CpuF32;
use crate::assets::CpuNoiseRng;
use crate::assets::CpuQ80;
use crate::assets::QuantMode;
use crate::assets::RngConfig;
use crate::assets::fetch_cached_assets;
use crate::assets::load_speaker_proj_weight;
use crate::assets::load_tts_and_encoder;
use crate::assets::load_vb;
use crate::audio::read_wav_mono_24k_prompt;
use crate::audio::score_anchor_candidate;
use crate::audio::trim_anchor_frames;
use crate::config::IN_DIM;
use crate::config::MASTER_TIMBRE_PULL;
use crate::config::MAX_ANCHOR_FRAMES;
use crate::config::ModelSpec;
use crate::config::PROMPT_FRAMES_NOM;
use crate::hybrid::ModelProfile;
use crate::math::pull_toward_master_riemannian;
use crate::skin::AnchorMeta;
use crate::skin::bucket_key;
use crate::skin::compute_anchor_moments;
use crate::skin::load_anchor_overrides;
use crate::skin::load_manifest;
use crate::skin::pad_emotion_vec;
use crate::tags::prepare_text_for_tts;

const HIDDEN_PROBE_SENTENCES: [&str; 8] = [
    "Both configuration files match the schema on disk.",
    "Wait, did you really expect that plan to work on the first try?",
    "We shipped the release at 4:30 PM, and every check came back green!",
    "Take a slow breath and read the numbers again.",
    "If the cache misses twice, inspect the upstream index before retrying.",
    "That's fine, I suppose, though I'd rather verify the log myself.",
    "Three hundred twenty-five samples were queued across four workers.",
    "Hold on — stop everything and listen to this line closely.",
];

struct SelectedAnchor {
    id: String,
    score: f32,
    sliders: [u8; IN_DIM],
    frames: usize,
    emb: Vec<f32>,
}

/// Runs the `extract` subcommand to build `<profile>_<model>.safetensors` and
/// the companion dataset tensor file.
///
/// # Errors
///
/// Returns an error if manifest loading, WAV reading, Mimi encoding, override
/// validation, or safetensors serialization fails.
pub fn cmd_extract(spec: &ModelSpec, manifest_path: &str, master_wav: Option<&str>) -> Result<()> {
    println!("Loading {manifest_path}...");
    let rows = load_manifest(manifest_path)?;
    let anchors_path = spec.anchors_file();
    let overrides = load_anchor_overrides(&anchors_path)?;
    if !overrides.is_empty() {
        println!(
            "Loaded {} manual anchor override(s) from {anchors_path}.",
            overrides.len()
        );
    }
    println!(
        "Found {} entries. Loading {} MimiEnc weights (emb_dim={})...",
        rows.len(),
        spec.label,
        spec.emb_dim
    );

    let (weights_path, _) = fetch_cached_assets(spec)?;
    let vb = load_vb(&weights_path)?;
    let cfg = spec.build_config()?;
    let encoder = MimiEnc::<CpuF32>::load(&vb, &cfg)?;
    let emb_dim = spec.emb_dim;
    let speaker_proj_weight = if spec.has_low_rank_speaker_proj() {
        let w = load_speaker_proj_weight(&vb, spec)?;
        println!(
            "Loaded speaker_proj_weight [{emb_dim}, {}] for exact latent-subspace steering.",
            spec.latent_dim()
        );
        Some(w)
    } else {
        None
    };

    let master_mean = if let Some(m_path) = master_wav {
        let samples = read_wav_mono_24k_prompt(Path::new(m_path))?;
        let n_samples = samples.len();
        let audio_tensor = Tensor::from_vec(samples, (1, 1, n_samples), &xn::CPU)?;
        let cond = encoder.encode_audio(&audio_tensor)?;
        let t_frames = cond.dim(1usize)?;
        let flat = cond.to_vec()?;
        let start_f = 4.min(t_frames.saturating_sub(1));
        let end_f = t_frames.saturating_sub(4).max(start_f + 1);
        let slice = &flat[start_f * emb_dim..end_f * emb_dim];
        let (mean, _) = compute_anchor_moments(slice, end_f - start_f, emb_dim);
        println!(
            "Loaded master timbre reference '{m_path}' ({t_frames}f; Riemannian pull={:.0}%).",
            MASTER_TIMBRE_PULL * 100.0
        );
        Some(mean)
    } else {
        None
    };

    let mut x_all = Vec::with_capacity(rows.len() * IN_DIM);
    let mut style_all = Vec::with_capacity(rows.len() * emb_dim);
    let mut prompt_all = Vec::with_capacity(rows.len() * PROMPT_FRAMES_NOM * emb_dim);
    let mut prompt_frame_counts: Vec<i64> = Vec::with_capacity(rows.len());
    let mut carrier_all = Vec::with_capacity(rows.len());
    let mut best_per_bucket: HashMap<String, SelectedAnchor> = HashMap::new();

    for (idx, row) in rows.iter().enumerate() {
        let clean_rel = row.wav_path.replace('\\', "/");
        let sliders = pad_emotion_vec(&row.emotion_vec_255)?;
        let samples = read_wav_mono_24k_prompt(Path::new(&clean_rel))?;
        let candidate_score = score_anchor_candidate(&samples, row.is_carrier);

        let n_samples = samples.len();
        let audio_tensor = Tensor::from_vec(samples, (1, 1, n_samples), &xn::CPU)?;
        let cond = encoder.encode_audio(&audio_tensor)?;
        let raw_frames = cond.dim(1usize)?;
        let d_dim = cond.dim(2usize)?;
        if d_dim != emb_dim {
            bail!(
                "Expected embedding dim {emb_dim} for {}, got {d_dim}",
                spec.label
            );
        }
        if raw_frames < 3 {
            bail!("Clip {} encoded to only {raw_frames} frames", row.id);
        }
        let raw_flat = cond.to_vec()?;
        if !raw_flat.iter().all(|v| v.is_finite()) {
            bail!("Non-finite embedding values in {}", row.id);
        }

        let (mut flat, t_frames) = trim_anchor_frames(raw_flat, raw_frames, emb_dim);
        if let Some(ref m_mean) = master_mean {
            pull_toward_master_riemannian(&mut flat, t_frames, emb_dim, m_mean, MASTER_TIMBRE_PULL);
        }

        let natural_bucket = bucket_key(&row.id);
        for (override_bucket, wanted_id) in &overrides {
            if row.id == *wanted_id {
                best_per_bucket.insert(
                    override_bucket.clone(),
                    SelectedAnchor {
                        id: row.id.clone(),
                        score: 999.0,
                        sliders,
                        frames: t_frames,
                        emb: flat.clone(),
                    },
                );
            }
        }
        if !overrides.contains_key(&natural_bucket) {
            let take_this = match best_per_bucket.get(&natural_bucket) {
                None => true,
                Some(prev) => candidate_score > prev.score,
            };
            if take_this {
                best_per_bucket.insert(
                    natural_bucket,
                    SelectedAnchor {
                        id: row.id.clone(),
                        score: candidate_score,
                        sliders,
                        frames: t_frames,
                        emb: flat.clone(),
                    },
                );
            }
        }

        let active_frames = (t_frames - 1).max(1);
        let mut pooled = vec![0.0f32; emb_dim];
        for f in 0..active_frames {
            let slice = &flat[f * emb_dim..(f + 1) * emb_dim];
            for (d, &s) in pooled.iter_mut().zip(slice) {
                *d += s;
            }
        }
        for d in &mut pooled {
            *d /= active_frames as f32;
        }

        append_fixed_prompt_window(&mut prompt_all, &flat, t_frames, emb_dim, PROMPT_FRAMES_NOM);
        prompt_frame_counts.push(t_frames.min(PROMPT_FRAMES_NOM) as i64);
        x_all.extend(sliders.iter().map(|&v| f32::from(v)));
        style_all.extend_from_slice(&pooled);
        carrier_all.push(u8::from(row.is_carrier));

        if (idx + 1) % 30 == 0 || idx + 1 == rows.len() {
            println!("Encoded {}/{} clips...", idx + 1, rows.len());
        }
    }

    for (bucket, wanted_id) in &overrides {
        match best_per_bucket.get(bucket) {
            Some(sel) if sel.id == *wanted_id => {}
            _ => bail!(
                "Manual override in {anchors_path} requested '{wanted_id}' for bucket '{bucket}', \
                 but it was not found in {manifest_path}"
            ),
        }
    }

    let mut buckets: Vec<String> = best_per_bucket.keys().cloned().collect();
    buckets.sort();

    let mut anchor_metas = Vec::with_capacity(buckets.len());
    let mut anchor_sliders = Vec::with_capacity(buckets.len() * IN_DIM);
    let mut anchor_frames = Vec::with_capacity(buckets.len());
    let mut anchor_embs_flat = Vec::new();

    println!(
        "\nSelected {} pristine anchor(s) for {} (max {MAX_ANCHOR_FRAMES}f):",
        buckets.len(),
        spec.label
    );
    for bucket in &buckets {
        let sel = &best_per_bucket[bucket];
        println!(
            "  {:<18} -> {:<20} ({:02} frames, score={:.4})",
            bucket, sel.id, sel.frames, sel.score
        );
        anchor_metas.push(AnchorMeta {
            bucket: bucket.clone(),
            id: sel.id.clone(),
        });
        anchor_sliders.extend(sel.sliders.iter().map(|&v| f32::from(v)));
        anchor_frames.push(sel.frames as i64);
        anchor_embs_flat.extend_from_slice(&sel.emb);
    }

    let n = rows.len();
    let k = buckets.len();
    let total_anchor_frames = anchor_embs_flat.len() / emb_dim;
    let meta_json = serde_json::to_vec(&anchor_metas)?;

    let mut ds_tensors = HashMap::new();
    ds_tensors.insert(
        "emotion_vec_255".to_string(),
        TensorView::new(Dtype::F32, vec![n, IN_DIM], cast_slice(&x_all))?,
    );
    ds_tensors.insert(
        "style_emb".to_string(),
        TensorView::new(Dtype::F32, vec![n, emb_dim], cast_slice(&style_all))?,
    );
    ds_tensors.insert(
        "prompt_embs".to_string(),
        TensorView::new(
            Dtype::F32,
            vec![n, PROMPT_FRAMES_NOM, emb_dim],
            cast_slice(&prompt_all),
        )?,
    );
    ds_tensors.insert(
        "prompt_frame_counts".to_string(),
        TensorView::new(Dtype::I64, vec![n], cast_slice(&prompt_frame_counts))?,
    );
    ds_tensors.insert(
        "is_carrier".to_string(),
        TensorView::new(Dtype::U8, vec![n], &carrier_all)?,
    );
    ds_tensors.insert(
        "anchor_sliders".to_string(),
        TensorView::new(Dtype::F32, vec![k, IN_DIM], cast_slice(&anchor_sliders))?,
    );
    ds_tensors.insert(
        "anchor_frames".to_string(),
        TensorView::new(Dtype::I64, vec![k], cast_slice(&anchor_frames))?,
    );
    ds_tensors.insert(
        "anchor_embs_flat".to_string(),
        TensorView::new(
            Dtype::F32,
            vec![total_anchor_frames, emb_dim],
            cast_slice(&anchor_embs_flat),
        )?,
    );
    ds_tensors.insert(
        "anchor_meta_json".to_string(),
        TensorView::new(Dtype::U8, vec![meta_json.len()], &meta_json)?,
    );
    if let Some(ref w_spk) = speaker_proj_weight {
        ds_tensors.insert(
            "speaker_proj_weight".to_string(),
            TensorView::new(
                Dtype::F32,
                vec![emb_dim, spec.latent_dim()],
                cast_slice(w_spk),
            )?,
        );
    }
    let dataset_file = spec.dataset_file();
    if let Some(parent) = Path::new(&dataset_file).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    serialize_to_file(&ds_tensors, None, Path::new(&dataset_file))?;

    let mut skin_tensors = HashMap::new();
    skin_tensors.insert(
        "anchor_sliders".to_string(),
        TensorView::new(Dtype::F32, vec![k, IN_DIM], cast_slice(&anchor_sliders))?,
    );
    skin_tensors.insert(
        "anchor_frames".to_string(),
        TensorView::new(Dtype::I64, vec![k], cast_slice(&anchor_frames))?,
    );
    skin_tensors.insert(
        "anchor_embs_flat".to_string(),
        TensorView::new(
            Dtype::F32,
            vec![total_anchor_frames, emb_dim],
            cast_slice(&anchor_embs_flat),
        )?,
    );
    skin_tensors.insert(
        "anchor_meta_json".to_string(),
        TensorView::new(Dtype::U8, vec![meta_json.len()], &meta_json)?,
    );
    if let Some(ref w_spk) = speaker_proj_weight {
        skin_tensors.insert(
            "speaker_proj_weight".to_string(),
            TensorView::new(
                Dtype::F32,
                vec![emb_dim, spec.latent_dim()],
                cast_slice(w_spk),
            )?,
        );
    }
    let skin_file = spec.skin_file();
    serialize_to_file(&skin_tensors, None, Path::new(&skin_file))?;

    let skin_mb = std::fs::metadata(&skin_file)?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "\nPASS: Wrote {skin_file} ({k} anchors, {total_anchor_frames}f x {emb_dim}d, \
         {skin_mb:.2} MB)."
    );
    Ok(())
}

fn append_fixed_prompt_window(
    dst: &mut Vec<f32>,
    flat: &[f32],
    t_frames: usize,
    emb_dim: usize,
    target_frames: usize,
) {
    let keep = t_frames.min(target_frames);
    dst.extend_from_slice(&flat[..keep * emb_dim]);
    if keep < target_frames {
        let last = &flat[(keep.saturating_sub(1)) * emb_dim..keep.max(1) * emb_dim];
        for _ in keep..target_frames {
            dst.extend_from_slice(last);
        }
    }
}

/// Runs the `extract-hidden` subcommand (`SPEC-TTS-HYBRID-001` Rev 1.1.0) to
/// capture real Flow LM per-layer hidden states across all dataset clips and
/// write `<profile>_hidden_<model>.safetensors` for training Head B.
///
/// # Errors
///
/// Returns an error if manifest loading, model/encoder loading, audio encoding,
/// Flow LM stepping, or safetensors serialization fails.
pub fn cmd_extract_hidden(
    spec: &ModelSpec,
    manifest_path: &str,
    decode_steps: usize,
    num_probes: usize,
    temperature: f32,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_extract_hidden_impl::<CpuF32>(
            spec,
            manifest_path,
            decode_steps,
            num_probes,
            temperature,
            quant,
        ),
        QuantMode::Q80 => cmd_extract_hidden_impl::<CpuQ80>(
            spec,
            manifest_path,
            decode_steps,
            num_probes,
            temperature,
            quant,
        ),
    }
}

fn cmd_extract_hidden_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    manifest_path: &str,
    decode_steps: usize,
    num_probes: usize,
    temperature: f32,
    quant: QuantMode,
) -> Result<()> {
    let steps = decode_steps.clamp(1, 32);
    let probes = num_probes.clamp(1, HIDDEN_PROBE_SENTENCES.len());
    if !temperature.is_finite() || temperature < 0.0 {
        bail!("--temp must be a finite non-negative float, got {temperature}");
    }
    let profile = ModelProfile::for_kind(spec.kind);
    let num_layers = profile.num_layers;
    let d_model = profile.d_model;

    println!("Loading {manifest_path} for Flow LM hidden-state capture...");
    let rows = load_manifest(manifest_path)?;
    println!(
        "Found {} clips. Loading {} TTSModel + MimiEnc (quant={}, num_layers={num_layers}, \
         d_model={d_model}, steps={steps}, probes={probes}, T={temperature:.2})...",
        rows.len(),
        spec.label,
        quant.as_str()
    );

    let (model, encoder) = load_tts_and_encoder::<Q>(spec)?;
    let mut probe_token_sets = Vec::with_capacity(probes);
    for sentence in &HIDDEN_PROBE_SENTENCES[..probes] {
        let (prepared, _) = prepare_text_for_tts(sentence)?;
        probe_token_sets.push(model.flow_lm.conditioner.tokenize(&prepared)?);
    }

    let mut x_all = Vec::with_capacity(rows.len() * IN_DIM);
    let mut hidden_all = Vec::with_capacity(rows.len() * num_layers * d_model);
    let mut carrier_all = Vec::with_capacity(rows.len());

    for (idx, row) in rows.iter().enumerate() {
        let clean_rel = row.wav_path.replace('\\', "/");
        let sliders = pad_emotion_vec(&row.emotion_vec_255)?;
        let samples = read_wav_mono_24k_prompt(Path::new(&clean_rel))?;
        let n_samples = samples.len();
        let audio_tensor = Tensor::from_vec(samples, (1, 1, n_samples), &xn::CPU)?;
        let cond = encoder.encode_audio(&audio_tensor)?;
        let raw_frames = cond.dim(1usize)?;
        let raw_flat = cond.to_vec()?;
        let (flat, t_frames) = trim_anchor_frames(raw_flat, raw_frames, spec.emb_dim);
        let cond_tensor = Tensor::from_vec(flat, (1, t_frames, spec.emb_dim), model.device())?;

        let mut layer_accum = vec![0.0_f64; num_layers * d_model];
        for (probe_idx, probe_tokens) in probe_token_sets.iter().enumerate() {
            let budget = model.voice_prompt_len(t_frames) + probe_tokens.len() + steps + 2;
            let mut state = model.init_flow_lm_state(1, budget)?;
            model.prompt_audio(&mut state, &cond_tensor)?;
            model.prompt_text(&mut state, probe_tokens)?;

            let mut rng = CpuNoiseRng::new(
                42_u64.wrapping_add(probe_idx as u64),
                temperature,
                RngConfig::default(),
            );
            let mut prev_lat: Option<Tensor<f32, xn::CpuDevice>> = None;

            for _step in 0..steps {
                let input = match prev_lat.as_ref() {
                    None => ptts::flow_lm::StepInput::Bos { batch: 1 },
                    Some(lat) => ptts::flow_lm::StepInput::Latent(lat),
                };
                let (lat, _is_eos) = model.generate_step_with_hook(
                    &mut state,
                    input,
                    &mut rng,
                    |layer_idx, h| {
                        if layer_idx < num_layers {
                            let vals = h.to_vec()?;
                            let offset = vals.len().saturating_sub(d_model);
                            let slice = &vals[offset..];
                            let dst =
                                &mut layer_accum[layer_idx * d_model..(layer_idx + 1) * d_model];
                            for (acc, &v) in dst.iter_mut().zip(slice) {
                                *acc += f64::from(v);
                            }
                        }
                        Ok(h)
                    },
                )?;
                prev_lat = Some(lat);
            }
        }

        let inv_total = 1.0 / (probes * steps) as f64;
        for v in layer_accum {
            hidden_all.push((v * inv_total) as f32);
        }
        x_all.extend(sliders.iter().map(|&v| f32::from(v)));
        carrier_all.push(u8::from(row.is_carrier));

        if (idx + 1) % 20 == 0 || idx + 1 == rows.len() {
            println!(
                "Captured hidden states for {}/{} clips...",
                idx + 1,
                rows.len()
            );
        }
    }

    let n = rows.len();
    let mut tensors = HashMap::new();
    tensors.insert(
        "emotion_vec_255".to_string(),
        TensorView::new(Dtype::F32, vec![n, IN_DIM], cast_slice(&x_all))?,
    );
    tensors.insert(
        "hidden_states".to_string(),
        TensorView::new(
            Dtype::F32,
            vec![n, num_layers, d_model],
            cast_slice(&hidden_all),
        )?,
    );
    tensors.insert(
        "is_carrier".to_string(),
        TensorView::new(Dtype::U8, vec![n], &carrier_all)?,
    );
    let hidden_file = spec.hidden_file();
    if let Some(parent) = Path::new(&hidden_file).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    serialize_to_file(&tensors, None, Path::new(&hidden_file))?;
    let mb = std::fs::metadata(&hidden_file)?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "\nPASS: Wrote {hidden_file} ({n} clips x {num_layers} layers x {d_model}d, {mb:.2} MB)."
    );
    Ok(())
}
