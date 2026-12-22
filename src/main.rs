/*
######################################################
||                                                  ||
||  File:       main.rs                             ||
||  Abstract:   CLI entry point and dispatch.       ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Standalone pure-Rust tag-driven prosody engine and Gemini chat demo for
//! multi-profile voice skins on Kyutai Pocket TTS (`100m` default, `18m-base`, or
//! `18m-refl`). Supports 33 pristine anchors, Riemannian Tangent-Space ZCA +
//! Fréchet mean, full-covariance CORAL, Gaussian Wasserstein-2 (Bures)
//! barycenter multi-frame mixing, `SPEC-DSP-ORCH-001` 10-slot vocal mastering,
//! per-emotion temperature, mood-aware pauses, in-RAM prompt caching, and live
//! speaker playback.

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use rand::RngCore as _;

use crate::assets::DEFAULT_NOISE_CLAMP;
use crate::assets::DEFAULT_RNG_SEED;
use crate::assets::DEFAULT_SPHERICAL_MAX_NORM;
use crate::assets::QuantMode;
use crate::assets::RngBackend;
use crate::assets::RngConfig;
use crate::audio::MasterProfile;
use crate::commands::cmd_chat;
use crate::commands::cmd_demo_ab;
use crate::commands::cmd_demo_all;
use crate::commands::cmd_extract;
use crate::commands::cmd_extract_hidden;
use crate::commands::cmd_speak;
use crate::commands::cmd_speak_batch;
use crate::commands::cmd_speak_raw;
use crate::commands::cmd_speak_tags;
use crate::commands::cmd_synth;
use crate::config::DEFAULT_CHAT_LOG;
use crate::config::DEFAULT_CHAT_MODEL;
use crate::config::DEFAULT_MANIFEST;
use crate::config::DEFAULT_MIX_GAIN;
use crate::config::DEFAULT_PREP_PACE;
use crate::config::DEFAULT_PROFILE;
use crate::config::DEFAULT_TEMPLATE_FILE;
use crate::config::DEFAULT_TTS_MODEL;
use crate::config::IN_DIM;
use crate::config::ModelSpec;
use crate::hybrid::ALPHA_NOMINAL;
use crate::hybrid::BURES_MIX_DEFAULT;
use crate::hybrid::HybridMode;
use crate::hybrid::HybridRuntimeConfig;
use crate::hybrid::ModelProfile;
use crate::skin::SteerMode;

mod assets;
mod audio;
mod commands;
mod config;
mod hybrid;
mod math;
mod mlp;
mod skin;
mod synth;
mod tags;

fn parse_opt_f32_flag(args: &[String], flag: &str) -> Result<Option<f32>> {
    if let Some(pos) = args.iter().position(|a| a == flag) {
        let raw = args
            .get(pos + 1)
            .with_context(|| format!("Missing float value after {flag}"))?;
        let val: f32 = raw
            .parse()
            .with_context(|| format!("Invalid {flag} value '{raw}'"))?;
        if !val.is_finite() || val < 0.0 {
            bail!("{flag} must be a finite non-negative float");
        }
        Ok(Some(val))
    } else {
        Ok(None)
    }
}

fn parse_opt_usize_flag(args: &[String], flag: &str) -> Result<Option<usize>> {
    if let Some(pos) = args.iter().position(|a| a == flag) {
        let raw = args
            .get(pos + 1)
            .with_context(|| format!("Missing integer value after {flag}"))?;
        let val: usize = raw
            .parse()
            .with_context(|| format!("Invalid {flag} value '{raw}'"))?;
        Ok(Some(val))
    } else {
        Ok(None)
    }
}

fn parse_opt_str_flag<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>> {
    if let Some(pos) = args.iter().position(|a| a == flag) {
        let raw = args
            .get(pos + 1)
            .with_context(|| format!("Missing value after {flag}"))?;
        Ok(Some(raw.as_str()))
    } else {
        Ok(None)
    }
}

fn parse_tts_model(args: &[String]) -> Result<ModelSpec> {
    let raw = parse_opt_str_flag(args, "--tts-model")?
        .or(parse_opt_str_flag(args, "--engine")?)
        .unwrap_or(DEFAULT_TTS_MODEL);
    let profile = parse_opt_str_flag(args, "--profile")?
        .or(parse_opt_str_flag(args, "--voice")?)
        .unwrap_or(DEFAULT_PROFILE);
    ModelSpec::from_name_and_profile(raw, profile)
}

fn parse_steer_mode(args: &[String]) -> Result<SteerMode> {
    match parse_opt_str_flag(args, "--steer-mode")? {
        Some(raw) => SteerMode::from_name(raw),
        None => Ok(SteerMode::default()),
    }
}

fn parse_hybrid_mode(args: &[String]) -> Result<HybridMode> {
    match parse_opt_str_flag(args, "--hybrid-mode")? {
        Some(raw) => HybridMode::from_name(raw),
        None => Ok(HybridMode::default()),
    }
}

fn parse_master_profile(args: &[String]) -> Result<MasterProfile> {
    match parse_opt_str_flag(args, "--master-profile")? {
        Some(raw) => MasterProfile::from_name(raw),
        None => Ok(MasterProfile::default()),
    }
}

fn print_usage() {
    println!("emotion-mlp-lab — Pocket TTS Multi-Profile Prosody Engine & Gemini Chat Demo");
    println!();
    println!("Global Flags:");
    println!(
        "  --profile <name>                                     \
         (alias: --voice, default: sourcherry)"
    );
    println!("  --tts-model <100m|100m-v2|100m-rl|18m-base|18m-refl> (default: 100m)");
    println!(
        "  --quant <f32|q80>                                    \
         (default: q80 for chat, f32 otherwise)"
    );
    println!("  --steer-mode <bures|coral|tangent-zca|adain|mlp>     (default: bures)");
    println!("  --hybrid-mode <seed-only|nudge-only|dual-hybrid>     (default: seed-only)");
    println!(
        "  --hybrid-alpha <0.0..1.2>                            (default: {ALPHA_NOMINAL:.2})"
    );
    println!(
        "  --bures-mix <0.0..1.0>                               \
         (default: {BURES_MIX_DEFAULT:.2}, damp dual-hybrid prompt toward neutral)"
    );
    println!(
        "  --hook-layer <idx>                                   \
         (100m: 2..=4 def 3; 18m: 3..=5 def 4)"
    );
    println!(
        "  --master-profile <post-gen-tts|raw-clone|pre-extract|\
         spoken-word|broadcast-vo|music-lead> (default: post-gen-tts)"
    );
    println!("  --rng <pcg32|legacy>                                 (default: pcg32)");
    println!("  --seed <u64|random>                                  (default: 42)");
    println!("  --noise-clamp <f32>                                  (default: 0.0, 0 disables)");
    println!(
        "  --rng-norm-cap <f32>                                 \
         (default: 7.2, 0 disables 32-D cap)"
    );
    println!();
    println!("Commands:");
    println!(
        "  extract [manifest.jsonl] [--master <wav>]              \
         Build <profile>_<model>.safetensors (prep pace: {DEFAULT_PREP_PACE:.2}x)"
    );
    println!(
        "  extract-hidden [manifest.jsonl] [--steps 8] [--probes 8] [--temp 0.45] \
         [--quant f32|q80] Capture Flow LM hidden states -> \
         <profile>_hidden_<model>.safetensors"
    );
    println!(
        "  chat --key-file <file> [--model gemini-3.5-flash-lite] \
         Live Gemini chat + speaker playback + RAM cache"
    );
    println!(
        "  speak-tags <out.wav> \"[<sarcastic 70%, amused 30%>]\"   \
         Speak single or mixed tagged LLM stream"
    );
    println!(
        "  speak-batch <jobs.jsonl> [--gain f] [--temp f]         \
         Render JSONL batch with one model load + KV cache"
    );
    println!(
        "  demo-all [--gain f] [--temp f]                         \
         Render carrier, expressive, stream, & mix demos"
    );
    println!(
        "  demo-ab [--gain f] [--temp f]                          \
         A/B compare 100m, 18m-base, & 18m-refl skins"
    );
    println!(
        "  speak-raw <out.wav> <ref.wav> \"<text>\" [--temp f]      \
         Ground-truth synthesis from a single WAV"
    );
    println!(
        "  speak <out.wav> \"<text>\" <11 ints 0..255>              \
         Synthesize from an 11-axis slider vector"
    );
    println!(
        "  synth <out.safetensors> <11 ints 0..255>               \
         Export Pocket TTS KV-cache voice state"
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let spec = parse_tts_model(&args)?;
    let steer_mode = parse_steer_mode(&args)?;
    let hybrid_mode = parse_hybrid_mode(&args)?;
    let hybrid_alpha = parse_opt_f32_flag(&args, "--hybrid-alpha")?.unwrap_or(ALPHA_NOMINAL);
    let hook_layer = parse_opt_usize_flag(&args, "--hook-layer")?;
    let bures_mix = parse_opt_f32_flag(&args, "--bures-mix")?.unwrap_or(BURES_MIX_DEFAULT);
    let model_profile = ModelProfile::for_kind(spec.kind);
    let hybrid_cfg =
        HybridRuntimeConfig::build(&model_profile, hybrid_mode, hybrid_alpha, hook_layer)?
            .with_bures_mix(bures_mix)?;
    let master_profile = parse_master_profile(&args)?;
    let quant_override = match parse_opt_str_flag(&args, "--quant")? {
        Some(raw) => Some(QuantMode::from_name(raw)?),
        None => None,
    };
    let rng_backend = match parse_opt_str_flag(&args, "--rng")? {
        Some(raw) => RngBackend::from_name(raw)?,
        None => RngBackend::default(),
    };
    let seed = match parse_opt_str_flag(&args, "--seed")? {
        Some(raw)
            if matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "random" | "rand" | "auto"
            ) =>
        {
            let s = rand::rng().next_u64();
            println!("[rng] Random seed: {s}");
            s
        }
        Some(raw) => raw
            .trim()
            .parse::<u64>()
            .with_context(|| format!("Invalid --seed '{raw}' (expected u64 or 'random')"))?,
        None => DEFAULT_RNG_SEED,
    };
    let noise_clamp = parse_opt_f32_flag(&args, "--noise-clamp")?.unwrap_or(DEFAULT_NOISE_CLAMP);
    let spherical_max_norm =
        parse_opt_f32_flag(&args, "--rng-norm-cap")?.unwrap_or(DEFAULT_SPHERICAL_MAX_NORM);
    let rng_cfg = RngConfig {
        backend: rng_backend,
        seed,
        noise_clamp,
        spherical_max_norm,
    };

    match args.get(1).map(String::as_str) {
        Some("extract") => {
            let manifest = args
                .get(2)
                .filter(|a| !a.starts_with("--"))
                .map(String::as_str)
                .unwrap_or(DEFAULT_MANIFEST);
            let master = parse_opt_str_flag(&args[2..], "--master")?;
            cmd_extract(&spec, manifest, master)
        }
        Some("extract-hidden") => {
            let manifest = args
                .get(2)
                .filter(|a| !a.starts_with("--"))
                .map(String::as_str)
                .unwrap_or(DEFAULT_MANIFEST);
            let steps = parse_opt_usize_flag(&args[2..], "--steps")?.unwrap_or(8);
            let probes = parse_opt_usize_flag(&args[2..], "--probes")?.unwrap_or(8);
            let temp = parse_opt_f32_flag(&args[2..], "--temp")?.unwrap_or(0.45);
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_extract_hidden(&spec, manifest, steps, probes, temp, quant)
        }
        Some("chat") => {
            let key_file = parse_opt_str_flag(&args[2..], "--key-file")?;
            let gemini_model =
                parse_opt_str_flag(&args[2..], "--model")?.unwrap_or(DEFAULT_CHAT_MODEL);
            let template =
                parse_opt_str_flag(&args[2..], "--template")?.unwrap_or(DEFAULT_TEMPLATE_FILE);
            let log_path = parse_opt_str_flag(&args[2..], "--log")?.unwrap_or(DEFAULT_CHAT_LOG);
            let gain = parse_opt_f32_flag(&args[2..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let temp = parse_opt_f32_flag(&args[2..], "--temp")?;
            let quant = quant_override.unwrap_or(QuantMode::Q80);
            cmd_chat(
                &spec,
                key_file,
                gemini_model,
                template,
                log_path,
                gain,
                steer_mode,
                hybrid_cfg,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        Some("speak-tags") => {
            let out_wav = args.get(2).context(
                "Usage: speak-tags <out.wav> \"[<sarcastic 70%, amused 30%> \\\"Sure.\\\"]\" \
                 [--tts-model 100m|100m-v2|100m-rl|18m-base|18m-refl] [--quant f32|q80] \
                 [--steer-mode bures|coral|tangent-zca|adain|mlp] \
                 [--hybrid-mode seed-only|nudge-only|dual-hybrid]",
            )?;
            let tagged = args.get(3).context("Missing tagged text string")?;
            let gain = parse_opt_f32_flag(&args[4..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let temp = parse_opt_f32_flag(&args[4..], "--temp")?;
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_speak_tags(
                &spec,
                out_wav,
                tagged,
                gain,
                steer_mode,
                hybrid_cfg,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        Some("speak-batch") => {
            let jobs_jsonl = args.get(2).context(
                "Usage: speak-batch <jobs.jsonl> \
                 [--tts-model 100m|100m-v2|100m-rl|18m-base|18m-refl] \
                 [--quant f32|q80] [--gain f] [--temp f]",
            )?;
            let gain = parse_opt_f32_flag(&args[3..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let temp = parse_opt_f32_flag(&args[3..], "--temp")?;
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_speak_batch(
                &spec,
                jobs_jsonl,
                gain,
                steer_mode,
                hybrid_cfg,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        Some("speak-raw") => {
            let out_wav = args.get(2).context(
                "Usage: speak-raw <out.wav> <ref.wav> \"<text>\" \
                 [--tts-model 100m|100m-v2|100m-rl|18m-base|18m-refl] \
                 [--quant f32|q80] [--temp f]",
            )?;
            let ref_wav = args.get(3).context("Missing reference WAV path")?;
            let text = args.get(4).context("Missing text string")?;
            let temp = parse_opt_f32_flag(&args[5..], "--temp")?.unwrap_or(0.60);
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_speak_raw(
                &spec,
                out_wav,
                ref_wav,
                text,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        Some("speak") => {
            let out_wav = args.get(2).context(
                "Usage: speak <out.wav> \"<text>\" <11 ints 0..255> \
                 [--tts-model 100m|100m-v2|100m-rl|18m-base|18m-refl] [--quant f32|q80]",
            )?;
            let text = args.get(3).context("Missing text string")?;
            if args.len() < 4 + IN_DIM {
                bail!("Expected {IN_DIM} slider values (0..255) after text");
            }
            let mut sliders = [0u8; IN_DIM];
            for (i, arg) in args[4..4 + IN_DIM].iter().enumerate() {
                sliders[i] = arg
                    .parse()
                    .with_context(|| format!("Invalid u8 slider '{arg}'"))?;
            }
            let gain =
                parse_opt_f32_flag(&args[4 + IN_DIM..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let temp = parse_opt_f32_flag(&args[4 + IN_DIM..], "--temp")?;
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_speak(
                &spec,
                out_wav,
                text,
                &sliders,
                gain,
                steer_mode,
                hybrid_cfg,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        Some("synth") => {
            let out_path = args.get(2).context(
                "Usage: synth <out.safetensors> <11 ints 0..255> \
                 [--tts-model 100m|100m-v2|100m-rl|18m-base|18m-refl] [--quant f32|q80]",
            )?;
            if args.len() < 3 + IN_DIM {
                bail!("Expected {IN_DIM} slider values (0..255)");
            }
            let mut sliders = [0u8; IN_DIM];
            for (i, arg) in args[3..3 + IN_DIM].iter().enumerate() {
                sliders[i] = arg
                    .parse()
                    .with_context(|| format!("Invalid u8 slider '{arg}'"))?;
            }
            let gain =
                parse_opt_f32_flag(&args[3 + IN_DIM..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_synth(&spec, out_path, &sliders, gain, steer_mode, quant)
        }
        Some("demo-all") => {
            let gain = parse_opt_f32_flag(&args[2..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let temp = parse_opt_f32_flag(&args[2..], "--temp")?;
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_demo_all(
                &spec,
                gain,
                steer_mode,
                hybrid_cfg,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        Some("demo-ab") => {
            let gain = parse_opt_f32_flag(&args[2..], "--gain")?.unwrap_or(DEFAULT_MIX_GAIN);
            let temp = parse_opt_f32_flag(&args[2..], "--temp")?;
            let quant = quant_override.unwrap_or(QuantMode::F32);
            cmd_demo_ab(
                &spec,
                gain,
                steer_mode,
                hybrid_mode,
                hybrid_alpha,
                hook_layer,
                master_profile,
                temp,
                rng_cfg,
                quant,
            )
        }
        _ => {
            print_usage();
            Ok(())
        }
    }
}
