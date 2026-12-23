/*
######################################################
||                                                  ||
||  File:       chat.rs                             ||
||  Abstract:   Live Gemini chat + audio playback.  ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Interactive Gemini chat loop with prosody-tagged dialogue synthesis, in-RAM
//! prompt caching, and live speaker playback via `rodio`.

use std::fs::OpenOptions;
use std::io::Write as _;
use std::time::Duration;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use rodio::OutputStream;
use rodio::Sink;
use rodio::buffer::SamplesBuffer;
use xn::BackendQ;

use crate::assets::CpuF32;
use crate::assets::CpuQ80;
use crate::assets::QuantMode;
use crate::assets::RngConfig;
use crate::assets::load_tts_only;
use crate::audio::MasterProfile;
use crate::config::ModelSpec;
use crate::config::SAMPLE_RATE;
use crate::hybrid::HybridRuntimeConfig;
use crate::skin::LoadedSkin;
use crate::skin::PromptCache;
use crate::skin::SteerMode;
use crate::synth::synth_tagged_streaming;

/// Runs the interactive `chat` subcommand with live speaker playback.
///
/// # Errors
///
/// Returns an error if the API key, template, skin, TTS model, audio device,
/// or chat log file cannot be initialized.
#[expect(
    clippy::too_many_arguments,
    reason = "CLI subcommand parameters map directly to flags"
)]
pub fn cmd_chat(
    spec: &ModelSpec,
    key_file: Option<&str>,
    gemini_model: &str,
    template_path: &str,
    log_path: &str,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    match quant {
        QuantMode::F32 => cmd_chat_impl::<CpuF32>(
            spec,
            key_file,
            gemini_model,
            template_path,
            log_path,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
            quant,
        ),
        QuantMode::Q80 => cmd_chat_impl::<CpuQ80>(
            spec,
            key_file,
            gemini_model,
            template_path,
            log_path,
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
    reason = "CLI subcommand parameters map directly to flags"
)]
fn cmd_chat_impl<Q: BackendQ<T = f32, B = xn::CpuDevice>>(
    spec: &ModelSpec,
    key_file: Option<&str>,
    gemini_model: &str,
    template_path: &str,
    log_path: &str,
    mix_gain: f32,
    steer_mode: SteerMode,
    hybrid_cfg: HybridRuntimeConfig,
    master_profile: MasterProfile,
    temp_override: Option<f32>,
    rng_cfg: RngConfig,
    quant: QuantMode,
) -> Result<()> {
    let api_key = load_gemini_api_key(key_file)?;
    let system_prompt = std::fs::read_to_string(template_path)
        .with_context(|| format!("Cannot read prosody template {template_path}"))?;
    let skin = LoadedSkin::load(spec)?;
    skin.ensure_modes_ready(steer_mode, hybrid_cfg)?;
    println!(
        "Loading {} {} ({} anchors, quant={}, steer={}, hybrid={}, master={}) + audio output...",
        spec.profile_name(),
        spec.label,
        skin.anchors.len(),
        quant.as_str(),
        steer_mode.as_str(),
        hybrid_cfg.mode.as_str(),
        master_profile.as_str()
    );
    let model = load_tts_only::<Q>(spec)?;
    let (_stream, stream_handle) =
        OutputStream::try_default().context("Failed to open default audio output device")?;

    let mut cache = PromptCache::<Q>::new();
    let mut history: Vec<serde_json::Value> = Vec::new();
    let mut log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .with_context(|| format!("Cannot open chat log {log_path}"))?;

    println!(
        "\n=== {} Gemini Chat Demo (tts={}, quant={}, llm={gemini_model}, steer={}, master={}) ===",
        spec.profile_name(),
        spec.label,
        quant.as_str(),
        steer_mode.as_str(),
        master_profile.as_str()
    );
    println!("Type a message and press Enter. Type 'quit' to exit.\n");

    let stdin = std::io::stdin();
    let mut input = String::new();
    loop {
        print!("You> ");
        std::io::stdout().flush()?;
        input.clear();
        if stdin.read_line(&mut input)? == 0 {
            break;
        }
        let user_msg = input.trim();
        if user_msg.is_empty() {
            continue;
        }
        if user_msg.eq_ignore_ascii_case("quit") || user_msg.eq_ignore_ascii_case("exit") {
            break;
        }

        history.push(serde_json::json!({
            "role": "user",
            "parts": [{ "text": user_msg }]
        }));

        let raw_reply = match call_gemini_chat(&api_key, gemini_model, &system_prompt, &history) {
            Ok(r) => r,
            Err(e) => {
                println!("FAIL [gemini]: {e:#}");
                history.pop();
                continue;
            }
        };
        let reply = sanitize_truncated_reply(&raw_reply);
        if reply.is_empty() {
            println!("WARN [gemini]: Empty or truncated tag response; try sending again.\n");
            history.pop();
            continue;
        }

        println!("{}> {reply}", spec.profile_name());
        writeln!(log_file, "USER: {user_msg}\nAGENT: {reply}\n")?;
        log_file.flush()?;

        history.push(serde_json::json!({
            "role": "model",
            "parts": [{ "text": reply }]
        }));

        let sink = Sink::try_new(&stream_handle)?;
        match synth_tagged_streaming(
            &model,
            &skin,
            &mut cache,
            &reply,
            mix_gain,
            steer_mode,
            hybrid_cfg,
            master_profile,
            temp_override,
            rng_cfg,
            |mut pcm, pause_ms| {
                if pause_ms > 0 {
                    let pause_samples = (SAMPLE_RATE * pause_ms) / 1000;
                    pcm.extend(std::iter::repeat_n(0.0f32, pause_samples));
                }
                sink.append(SamplesBuffer::new(1, SAMPLE_RATE as u32, pcm));
            },
        ) {
            Ok(_) => {
                sink.sleep_until_end();
                println!(
                    "  [cache] hits={} misses={} unique={}\n",
                    cache.hits,
                    cache.misses,
                    cache.entries.len()
                );
            }
            Err(e) => {
                sink.stop();
                println!("FAIL [tts]: {e:#}\n");
            }
        }
    }

    println!(
        "Session ended. Chat logged to {log_path} (cache hits={}, misses={}).",
        cache.hits, cache.misses
    );
    Ok(())
}

fn load_gemini_api_key(key_file: Option<&str>) -> Result<String> {
    if let Some(path) = key_file {
        let key = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read API key file {path}"))?
            .trim()
            .to_string();
        if !key.is_empty() {
            return Ok(key);
        }
    }
    for default_file in ["gemini_api_key.txt", "gemini-api-key.txt"] {
        if let Ok(raw) = std::fs::read_to_string(default_file)
            && let Some(key) = raw
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with('#'))
        {
            return Ok(key.to_string());
        }
    }
    if let Ok(key) = std::env::var("GEMINI_API_KEY") {
        let clean = key.trim().to_string();
        if !clean.is_empty() {
            return Ok(clean);
        }
    }
    bail!(
        "Provide --key-file <path>, place gemini_api_key.txt / gemini-api-key.txt in repo root, \
         or set GEMINI_API_KEY"
    )
}

fn call_gemini_chat(
    api_key: &str,
    model_id: &str,
    system_prompt: &str,
    history: &[serde_json::Value],
) -> Result<String> {
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/\
         {model_id}:generateContent?key={api_key}"
    );
    let body = serde_json::json!({
        "system_instruction": {
            "parts": [{ "text": system_prompt }]
        },
        "contents": history,
        "generationConfig": {
            "temperature": 0.85,
            "maxOutputTokens": 1024
        }
    });
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(Duration::from_secs(60))
        .build();
    let resp: serde_json::Value = agent
        .post(&url)
        .send_json(body)
        .context("Gemini API HTTP request failed")?
        .into_json()
        .context("Failed to parse Gemini API JSON response")?;

    let text = resp
        .pointer("/candidates/0/content/parts/0/text")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| format!("Gemini returned no text candidate: {resp}"))?;
    Ok(text.to_string())
}

/// Strips an empty trailing `[<...` stub (no spoken words after `>`) while
/// letting `parse_tagged_stream` auto-complete any trailing tag that already
/// contains spoken text.
fn sanitize_truncated_reply(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(last_open) = trimmed.rfind("[<") {
        let tail = &trimmed[last_open..];
        if !tail.contains(']') && !tail.contains('"') {
            let has_text_after_gt = tail
                .find('>')
                .is_some_and(|gt| !tail[gt + 1..].trim().is_empty());
            if !has_text_after_gt {
                return trimmed[..last_open].trim().to_string();
            }
        }
    }
    trimmed.to_string()
}
