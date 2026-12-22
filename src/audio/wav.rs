/*
######################################################
||                                                  ||
||  File:       wav.rs                              ||
||  Abstract:   Resilient WAV reader and writer.    ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! WAV prompt loading (with `WAVE_FORMAT_EXTENSIBLE` and non-standard `fmt `
//! chunk fallback when `hound` rejects DAW/recorder headers), trailing-pause
//! trimming, and 16-bit PCM WAV output.

use std::path::Path;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;

use crate::assets::Pcg32;
use crate::config::SAMPLE_RATE;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

// Standard KSDATAFORMAT_SUBTYPE_PCM and KSDATAFORMAT_SUBTYPE_IEEE_FLOAT GUIDs.
const SUBFORMAT_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const SUBFORMAT_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Trims trailing silence beyond a `-50 dB` floor, applies a 30 ms half-cosine
/// fade-out, and appends a 40 ms silence pad so Pocket TTS prompts terminate
/// cleanly without harsh cutoff artifacts.
pub fn end_on_pause(wav: &[f32], sample_rate: usize) -> Vec<f32> {
    let (pause_sec, fade_sec, floor_db) = (0.04, 0.03, 50.0f32);
    let frame = ((0.02 * sample_rate as f64) as usize).max(1);
    let n = wav.len() / frame;
    if n == 0 {
        return wav.to_vec();
    }
    let db: Vec<f32> = wav[..n * frame]
        .chunks_exact(frame)
        .map(|chunk| {
            let rms = (chunk.iter().map(|v| v * v).sum::<f32>() / frame as f32).sqrt();
            20.0 * (rms + 1e-12).log10()
        })
        .collect();
    let max_db = db.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let last_loud = db.iter().rposition(|&d| d > max_db - floor_db).unwrap_or(0);
    let end = (last_loud + 1) * frame;
    let mut out = wav[..end].to_vec();
    let fade = ((fade_sec * sample_rate as f64) as usize).min(end);
    for i in 0..fade {
        let gain = if fade == 1 {
            1.0
        } else {
            let t = i as f32 / (fade - 1) as f32;
            0.5 * (1.0 + (std::f32::consts::PI * t).cos())
        };
        out[end - fade + i] *= gain;
    }
    out.extend(std::iter::repeat_n(
        0.0,
        (pause_sec * sample_rate as f64) as usize,
    ));
    out
}

/// Reads a WAV file, mixes down to mono, resamples to 24 kHz if needed, and
/// appends a clean prompt pause.
///
/// Uses `hound::WavReader` first and falls back to a permissive RIFF/WAV parser
/// when `hound` rejects `WAVE_FORMAT_EXTENSIBLE` or extended `fmt ` headers.
///
/// # Errors
///
/// Returns an error if the file cannot be read, uses an unsupported codec, or
/// fails resampling.
pub fn read_wav_mono_24k_prompt(path: &Path) -> Result<Vec<f32>> {
    let (mono, src_rate) = match read_wav_via_hound(path) {
        Ok(parsed) => parsed,
        Err(hound_err) => read_wav_permissive(path).with_context(|| {
            format!(
                "Failed to read WAV {} (hound: {hound_err:#}; tip: run vocal_pipeline_orch.py \
                 --profile pre_extract --bits 16 to normalize to 16-bit PCM WAV)",
                path.display()
            )
        })?,
    };

    let resampled = if src_rate != SAMPLE_RATE {
        ptts::audio::resample(mono, src_rate, SAMPLE_RATE)?
    } else {
        mono
    };
    let mut prompt = end_on_pause(&resampled, SAMPLE_RATE);
    // Align with upstream xn-ptts conditioning: DC removal + linear BS.1770-4 -18.0 LUFS
    // normalization with zero dynamic compression before MimiEnc.
    ptts::utils::normalize_loudness(&mut prompt, SAMPLE_RATE as u32)?;
    Ok(prompt)
}

/// Writes mono 24 kHz PCM samples as standard 16-bit integer WAV with 40 ms
/// leading and 160 ms trailing silence padding.
///
/// # Errors
///
/// Returns an error if `pcm` is empty, contains non-finite values, or cannot
/// be written to disk.
pub fn write_wav_direct(out_wav_path: &Path, pcm: &[f32]) -> Result<f32> {
    if pcm.is_empty() {
        bail!("Cannot write 0 audio samples");
    }
    if !pcm.iter().all(|v| v.is_finite()) {
        bail!("PCM contains non-finite (NaN/Inf) samples");
    }
    let peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if let Some(parent) = out_wav_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(out_wav_path, spec)?;

    let lead_zeros = SAMPLE_RATE * 40 / 1000;
    let tail_zeros = SAMPLE_RATE * 160 / 1000;
    for _ in 0..lead_zeros {
        writer.write_sample(0i16)?;
    }
    let mut dither_rng = Pcg32::with_seed(0xD17E_2016_u64);
    for &s in pcm {
        writer.write_sample(quantize_i16_tpdf(s, &mut dither_rng))?;
    }
    for _ in 0..tail_zeros {
        writer.write_sample(0i16)?;
    }
    writer.finalize()?;
    Ok(peak)
}

fn quantize_i16_tpdf(sample: f32, rng: &mut Pcg32) -> i16 {
    // 1 LSB triangular PDF dither: u1 - u2 in (-1.0, +1.0)
    let tpdf = rng.next_unit_f32() - rng.next_unit_f32();
    let scaled = sample.clamp(-1.0, 1.0) * 32767.0 + tpdf;
    scaled.round().clamp(-32768.0, 32767.0) as i16
}

fn read_wav_via_hound(path: &Path) -> Result<(Vec<f32>, usize)> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let channels = (spec.channels as usize).max(1);
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok((mix_to_mono(&raw, channels), spec.sample_rate as usize))
}

fn read_wav_permissive(path: &Path) -> Result<(Vec<f32>, usize)> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed to read raw bytes from {}", path.display()))?;
    decode_wav_bytes_permissive(&bytes)
}

fn decode_wav_bytes_permissive(bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("Not a valid RIFF/WAVE file");
    }

    let mut fmt_tag: Option<u16> = None;
    let mut channels: usize = 0;
    let mut sample_rate: usize = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_size).min(bytes.len());
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                bail!("Truncated WAV fmt chunk ({} bytes)", payload.len());
            }
            let raw_tag = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]) as usize;
            sample_rate =
                u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            let resolved_tag = if raw_tag == WAVE_FORMAT_EXTENSIBLE {
                if payload.len() < 40 {
                    bail!(
                        "WAVE_FORMAT_EXTENSIBLE fmt chunk too short ({} bytes)",
                        payload.len()
                    );
                }
                let subformat = &payload[24..40];
                if subformat == SUBFORMAT_PCM {
                    WAVE_FORMAT_PCM
                } else if subformat == SUBFORMAT_IEEE_FLOAT {
                    WAVE_FORMAT_IEEE_FLOAT
                } else {
                    bail!("Unsupported WAVE_FORMAT_EXTENSIBLE subformat GUID");
                }
            } else {
                raw_tag
            };
            fmt_tag = Some(resolved_tag);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are word-aligned (pad byte when chunk_size is odd).
        let padded = chunk_size + (chunk_size & 1);
        pos = payload_start.saturating_add(padded);
    }

    let tag = fmt_tag.context("WAV file missing fmt chunk")?;
    let data = data_slice.context("WAV file missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        bail!("Invalid WAV channel count ({channels}) or sample rate ({sample_rate})");
    }

    let raw = match (tag, bits_per_sample) {
        (WAVE_FORMAT_PCM, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
            .collect::<Vec<_>>(),
        (WAVE_FORMAT_PCM, 24) => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| {
                // Sign-extend 24-bit little-endian integer into i32.
                let sign = if b[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                let val = i32::from_le_bytes([b[0], b[1], b[2], sign]);
                val as f32 / 8_388_608.0
            })
            .collect::<Vec<_>>(),
        (WAVE_FORMAT_PCM, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as f32 / 2_147_483_648.0)
            .collect::<Vec<_>>(),
        (WAVE_FORMAT_IEEE_FLOAT, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>(),
        (WAVE_FORMAT_IEEE_FLOAT, 64) => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b) as f32)
            .collect::<Vec<_>>(),
        _ => bail!("Unsupported WAV format tag 0x{tag:04X} with {bits_per_sample}-bit samples"),
    };

    Ok((mix_to_mono(&raw, channels), sample_rate))
}

fn mix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv = 1.0 / channels as f32;
    let mut mono = Vec::with_capacity(interleaved.len() / channels);
    for frame in interleaved.chunks_exact(channels) {
        mono.push(frame.iter().sum::<f32>() * inv);
    }
    mono
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_wave_format_extensible_24bit_pcm() {
        let mut buf = Vec::new();
        // RIFF header placeholder (size patched later).
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(b"WAVE");

        // 40-byte WAVE_FORMAT_EXTENSIBLE fmt chunk (1 ch, 24 kHz, 24-bit PCM).
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // channels
        buf.extend_from_slice(&24000u32.to_le_bytes()); // sample rate
        buf.extend_from_slice(&72000u32.to_le_bytes()); // byte rate
        buf.extend_from_slice(&3u16.to_le_bytes()); // block align
        buf.extend_from_slice(&24u16.to_le_bytes()); // bits per sample
        buf.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        buf.extend_from_slice(&24u16.to_le_bytes()); // valid bits
        buf.extend_from_slice(&4u32.to_le_bytes()); // channel mask
        buf.extend_from_slice(&SUBFORMAT_PCM);

        // Two 24-bit samples: +0.5 (0x400000) and -0.5 (0xC00000).
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&[0x00, 0x00, 0x40, 0x00, 0x00, 0xC0]);

        let riff_size = (buf.len() - 8) as u32;
        buf[4..8].copy_from_slice(&riff_size.to_le_bytes());

        let (mono, sr) = decode_wav_bytes_permissive(&buf).expect("should parse extensible WAV");
        assert_eq!(sr, 24000);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.5).abs() < 1e-6);
        assert!((mono[1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn tpdf_dither_is_deterministic_and_bounded_to_one_lsb() {
        let mut a = Pcg32::with_seed(0xD17E_2016_u64);
        let mut b = Pcg32::with_seed(0xD17E_2016_u64);
        for _ in 0..256 {
            let qa = quantize_i16_tpdf(0.0, &mut a);
            let qb = quantize_i16_tpdf(0.0, &mut b);
            assert_eq!(qa, qb);
            assert!(qa.abs() <= 1);
        }
        let pos_a = quantize_i16_tpdf(1.0, &mut a);
        let pos_b = quantize_i16_tpdf(1.0, &mut b);
        assert_eq!(pos_a, pos_b);
        assert!(pos_a >= 32766);
        assert!(quantize_i16_tpdf(-1.0, &mut a) <= -32766);
    }
}
