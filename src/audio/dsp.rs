/*
######################################################
||                                                  ||
||  File:       dsp.rs                              ||
||  Abstract:   SPEC-DSP-ORCH-001 10-slot DSP.      ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Pure-Rust IEEE-754 `f64` implementation of the unified 10-slot
//! `SPEC-DSP-ORCH-001` (Rev 1.0.0) vocal & TTS audio pipeline for
//! `f_s in {24000, 44100, 48000} Hz`:
//!
//! - **S0:** Validation, sample-rate gate & `2x` polyphase bridge (`24 -> 48 kHz` when S5 active)
//! - **S1:** Entry DC blocker (`R=0.9975`) + 2nd-order Butterworth HPF (`70–85 Hz`)
//! - **S2:** Subtractive RBJ mud/resonance bell (`300–350 Hz`, bypassed in `PreExtract`)
//! - **S3:** `4.5–9.0 kHz` bandpass sidechain lookahead de-esser (bypassed in `PreExtract`)
//! - **S4:** Linear spectral tilt + `3800 Hz` upper-mid bell (bypassed in `PreExtract`)
//! - **S5:** `LR4` 3-band warming core (`150 Hz / 4 kHz`, `4x` OS `PolyH2H3` or `AsymTanh`) + `10 Hz` post-DC blocker
//! - **S6:** Unified dynamics (Opto-only in `PreExtract`/`PostGenTts`; serial FET->Opto + optional NY blend otherwise)
//! - **S7:** Post-dynamics monotonic RBJ high-shelf air + micro-ambience IR (bypassed in `PreExtract`)
//! - **S8:** ITU-R BS.1770-4 K-weighted integrated loudness meter & calibration trim
//! - **S9:** `4x` monotonic-deque lookahead true-peak limiter (after `2x` decimation back to `24 kHz`) + smooth edge fades

use std::collections::HashMap;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::f64::consts::SQRT_2;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;

use anyhow::Result;
use anyhow::bail;
use rand_distr::Distribution as _;
use rand_distr::StandardNormal;

use crate::assets::Pcg32;

const NYQUIST_GUARD_RATIO: f64 = 0.45;
const DEESS_F_LO_HZ: f64 = 4500.0;
const DEESS_F_HI_HZ: f64 = 9000.0;
const BS1770_ABS_GATE_LKFS: f64 = -70.0;
const BS1770_REL_GATE_LU: f64 = -10.0;
const EPS_FLOOR: f64 = 1e-12;
const LIM_OS_FACTOR: usize = 4;

/// Canonical routing profile per `SPEC-DSP-ORCH-001` Rev 1.0.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MasterProfile {
    /// Post-synthesis TTS warming & mastering (`-16.0 LUFS`, `-1.5 dBTP`, default).
    #[default]
    PostGenTts,
    /// Strictly linear TTS encoder conditioning (`-19.0 LUFS`, `-3.0 dBTP`, 0.0% THD).
    PreExtract,
    /// Spoken-word / podcast mastering (`-16.0 LUFS`, `-3.0 dBTP`, `AsymTanh`, 2% IR).
    SpokenWord,
    /// EBU R128 broadcast voiceover (`-23.0 LUFS`, `-2.0 dBTP`, FET->Opto + 10% NY, +1 dB air).
    BroadcastVo,
    /// Dense vocal presence (`-14.0 LUFS`, `-1.0 dBTP`, `AsymTanh` 100%, 15% NY, 6% IR).
    MusicLead,
    /// Transparent clone-fidelity path: DC block + linear `-18.0 LUFS` + `-1.5 dBTP` guard only.
    RawClone,
}

impl MasterProfile {
    /// Parses a CLI `--master-profile` flag value.
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a known orchestration profile.
    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "post-gen-tts" | "post_gen_tts" | "post-tts" | "tts" => Ok(Self::PostGenTts),
            "pre-extract" | "pre_extract" | "dry-tts" | "dry_tts" | "dry" => Ok(Self::PreExtract),
            "spoken-word" | "spoken_word" | "spoken" => Ok(Self::SpokenWord),
            "broadcast-vo" | "broadcast_vo" | "broadcast" | "vo" => Ok(Self::BroadcastVo),
            "music-lead" | "music_lead" | "music" => Ok(Self::MusicLead),
            "raw-clone" | "raw_clone" | "raw" | "clone" | "transparent" => Ok(Self::RawClone),
            other => bail!(
                "Unknown --master-profile '{other}'. Expected: post-gen-tts (default), \
                 raw-clone, pre-extract, spoken-word, broadcast-vo, music-lead"
            ),
        }
    }

    /// Canonical CLI label for this profile.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PostGenTts => "post-gen-tts",
            Self::PreExtract => "pre-extract",
            Self::SpokenWord => "spoken-word",
            Self::BroadcastVo => "broadcast-vo",
            Self::MusicLead => "music-lead",
            Self::RawClone => "raw-clone",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShaperMode {
    Bypass,
    PolyH2H3,
    AsymTanh,
}

/// Bounded 10-slot orchestration envelope per `SPEC-DSP-ORCH-001` Section 6.
#[derive(Debug, Clone, Copy)]
struct OrchConfig {
    fs_hz: usize,
    dc_pole_r: f64,
    hpf_fc_hz: f64,
    sub_fc_hz: f64,
    sub_q: f64,
    sub_gain_db: f64,
    deess_thresh_db: f64,
    deess_ratio: f64,
    deess_max_gr_db: f64,
    deess_la_ms: f64,
    tilt_slope_db_oct: f64,
    tilt_pivot_hz: f64,
    dyn_3k5_fc_hz: f64,
    dyn_3k5_gain_db: f64,
    shaper_mode: ShaperMode,
    xo_lo_hz: f64,
    xo_hi_hz: f64,
    sat_g: f64,
    sat_b: f64,
    poly_a2: f64,
    poly_a3: f64,
    f_dc_post_hz: f64,
    warm_wet_mix: f64,
    fet_enable: bool,
    fet_thresh_db: f64,
    fet_ratio: f64,
    fet_knee_db: f64,
    fet_atk_ms: f64,
    fet_rel_ms: f64,
    opto_thresh_db: f64,
    opto_ratio: f64,
    opto_knee_db: f64,
    opto_atk_ms: f64,
    opto_rel_ms: f64,
    par_blend: f64,
    air_enable: bool,
    air_fc_hz: f64,
    air_gain_db: f64,
    ir_wet: f64,
    target_lufs: f64,
    tp_ceiling_dbtp: f64,
    lim_la_ms: f64,
    lim_rel_ms: f64,
}

impl OrchConfig {
    fn preset(profile: MasterProfile, fs_hz: usize) -> Result<Self> {
        if !matches!(fs_hz, 24_000 | 44_100 | 48_000) {
            bail!("Unsupported sample rate {fs_hz} Hz (expected 24000, 44100, or 48000)");
        }
        let cfg = match profile {
            MasterProfile::PreExtract | MasterProfile::RawClone => Self {
                fs_hz,
                dc_pole_r: 0.9975,
                hpf_fc_hz: 70.0,
                sub_fc_hz: 350.0,
                sub_q: 4.5,
                sub_gain_db: 0.0,
                deess_thresh_db: -22.0,
                deess_ratio: 4.0,
                deess_max_gr_db: 0.0,
                deess_la_ms: 1.0,
                tilt_slope_db_oct: 0.0,
                tilt_pivot_hz: 800.0,
                dyn_3k5_fc_hz: 3800.0,
                dyn_3k5_gain_db: 0.0,
                shaper_mode: ShaperMode::Bypass,
                xo_lo_hz: 150.0,
                xo_hi_hz: 4000.0,
                sat_g: 1.6,
                sat_b: 0.25,
                poly_a2: 0.08,
                poly_a3: 0.06,
                f_dc_post_hz: 10.0,
                warm_wet_mix: 0.0,
                fet_enable: false,
                fet_thresh_db: -18.0,
                fet_ratio: 4.0,
                fet_knee_db: 4.0,
                fet_atk_ms: 1.5,
                fet_rel_ms: 50.0,
                opto_thresh_db: -22.0,
                opto_ratio: 2.5,
                opto_knee_db: 6.0,
                opto_atk_ms: 15.0,
                opto_rel_ms: 180.0,
                par_blend: 0.0,
                air_enable: false,
                air_fc_hz: 12_000.0,
                air_gain_db: 0.0,
                ir_wet: 0.0,
                target_lufs: if profile == MasterProfile::RawClone {
                    -18.0
                } else {
                    -19.0
                },
                tp_ceiling_dbtp: if profile == MasterProfile::RawClone {
                    -1.5
                } else {
                    -3.0
                },
                lim_la_ms: 2.0,
                lim_rel_ms: 60.0,
            },
            MasterProfile::PostGenTts => Self {
                fs_hz,
                dc_pole_r: 0.9975,
                hpf_fc_hz: 75.0,
                sub_fc_hz: 350.0,
                sub_q: 4.5,
                sub_gain_db: -1.5,
                deess_thresh_db: -22.0,
                deess_ratio: 4.0,
                deess_max_gr_db: -2.5,
                deess_la_ms: 1.0,
                tilt_slope_db_oct: -0.4,
                tilt_pivot_hz: 800.0,
                dyn_3k5_fc_hz: 3800.0,
                dyn_3k5_gain_db: -1.5,
                shaper_mode: ShaperMode::PolyH2H3,
                xo_lo_hz: 150.0,
                xo_hi_hz: 4000.0,
                sat_g: 1.6,
                sat_b: 0.25,
                poly_a2: 0.05,
                poly_a3: 0.03,
                f_dc_post_hz: 10.0,
                warm_wet_mix: 0.25,
                fet_enable: false,
                fet_thresh_db: -18.0,
                fet_ratio: 4.0,
                fet_knee_db: 4.0,
                fet_atk_ms: 1.5,
                fet_rel_ms: 50.0,
                opto_thresh_db: -22.0,
                opto_ratio: 2.0,
                opto_knee_db: 8.0,
                opto_atk_ms: 15.0,
                opto_rel_ms: 180.0,
                par_blend: 0.0,
                air_enable: true,
                air_fc_hz: 8_500.0,
                air_gain_db: 0.8,
                ir_wet: 0.0,
                target_lufs: -16.0,
                tp_ceiling_dbtp: -1.5,
                lim_la_ms: 2.0,
                lim_rel_ms: 60.0,
            },
            MasterProfile::SpokenWord => Self {
                fs_hz,
                dc_pole_r: 0.9975,
                hpf_fc_hz: 80.0,
                sub_fc_hz: 320.0,
                sub_q: 4.5,
                sub_gain_db: -2.0,
                deess_thresh_db: -22.0,
                deess_ratio: 4.0,
                deess_max_gr_db: -3.0,
                deess_la_ms: 1.0,
                tilt_slope_db_oct: -0.6,
                tilt_pivot_hz: 800.0,
                dyn_3k5_fc_hz: 3800.0,
                dyn_3k5_gain_db: -2.0,
                shaper_mode: ShaperMode::AsymTanh,
                xo_lo_hz: 150.0,
                xo_hi_hz: 4000.0,
                sat_g: 1.4,
                sat_b: 0.20,
                poly_a2: 0.08,
                poly_a3: 0.06,
                f_dc_post_hz: 10.0,
                warm_wet_mix: 0.30,
                fet_enable: true,
                fet_thresh_db: -18.0,
                fet_ratio: 4.0,
                fet_knee_db: 4.0,
                fet_atk_ms: 1.5,
                fet_rel_ms: 50.0,
                opto_thresh_db: -22.0,
                opto_ratio: 2.5,
                opto_knee_db: 6.0,
                opto_atk_ms: 15.0,
                opto_rel_ms: 180.0,
                par_blend: 0.0,
                air_enable: false,
                air_fc_hz: 12_000.0,
                air_gain_db: 0.0,
                ir_wet: 0.02,
                target_lufs: -16.0,
                tp_ceiling_dbtp: -3.0,
                lim_la_ms: 2.0,
                lim_rel_ms: 60.0,
            },
            MasterProfile::BroadcastVo => Self {
                fs_hz,
                dc_pole_r: 0.9975,
                hpf_fc_hz: 80.0,
                sub_fc_hz: 300.0,
                sub_q: 4.5,
                sub_gain_db: -2.5,
                deess_thresh_db: -22.0,
                deess_ratio: 4.0,
                deess_max_gr_db: -4.0,
                deess_la_ms: 1.0,
                tilt_slope_db_oct: -0.5,
                tilt_pivot_hz: 800.0,
                dyn_3k5_fc_hz: 3800.0,
                dyn_3k5_gain_db: -2.0,
                shaper_mode: ShaperMode::Bypass,
                xo_lo_hz: 150.0,
                xo_hi_hz: 4000.0,
                sat_g: 1.6,
                sat_b: 0.25,
                poly_a2: 0.08,
                poly_a3: 0.06,
                f_dc_post_hz: 10.0,
                warm_wet_mix: 0.0,
                fet_enable: true,
                fet_thresh_db: -18.0,
                fet_ratio: 4.0,
                fet_knee_db: 4.0,
                fet_atk_ms: 1.5,
                fet_rel_ms: 50.0,
                opto_thresh_db: -22.0,
                opto_ratio: 2.5,
                opto_knee_db: 6.0,
                opto_atk_ms: 15.0,
                opto_rel_ms: 180.0,
                par_blend: 0.10,
                air_enable: true,
                air_fc_hz: if fs_hz == 24_000 { 10_500.0 } else { 12_000.0 },
                air_gain_db: 1.0,
                ir_wet: 0.0,
                target_lufs: -23.0,
                tp_ceiling_dbtp: -2.0,
                lim_la_ms: 2.0,
                lim_rel_ms: 60.0,
            },
            MasterProfile::MusicLead => Self {
                fs_hz,
                dc_pole_r: 0.9975,
                hpf_fc_hz: 85.0,
                sub_fc_hz: 300.0,
                sub_q: 4.5,
                sub_gain_db: -3.0,
                deess_thresh_db: -22.0,
                deess_ratio: 4.0,
                deess_max_gr_db: -3.5,
                deess_la_ms: 1.0,
                tilt_slope_db_oct: -0.7,
                tilt_pivot_hz: 800.0,
                dyn_3k5_fc_hz: 3800.0,
                dyn_3k5_gain_db: -2.5,
                shaper_mode: ShaperMode::AsymTanh,
                xo_lo_hz: 120.0,
                xo_hi_hz: 4500.0,
                sat_g: 1.6,
                sat_b: 0.25,
                poly_a2: 0.08,
                poly_a3: 0.06,
                f_dc_post_hz: 10.0,
                warm_wet_mix: 1.0,
                fet_enable: true,
                fet_thresh_db: -18.0,
                fet_ratio: 4.0,
                fet_knee_db: 4.0,
                fet_atk_ms: 1.5,
                fet_rel_ms: 50.0,
                opto_thresh_db: -22.0,
                opto_ratio: 2.5,
                opto_knee_db: 6.0,
                opto_atk_ms: 15.0,
                opto_rel_ms: 180.0,
                par_blend: 0.15,
                air_enable: true,
                air_fc_hz: 12_000.0,
                air_gain_db: 1.5,
                ir_wet: 0.06,
                target_lufs: -14.0,
                tp_ceiling_dbtp: -1.0,
                lim_la_ms: 2.0,
                lim_rel_ms: 60.0,
            },
        };
        let eff_fs = if cfg.fs_hz < 44_100 && cfg.shaper_mode != ShaperMode::Bypass {
            48_000
        } else {
            cfg.fs_hz
        };
        let nyq_guard = NYQUIST_GUARD_RATIO * eff_fs as f64;
        if cfg.air_enable && cfg.air_fc_hz > nyq_guard {
            bail!(
                "air_fc_hz={} exceeds Nyquist guard ({nyq_guard:.1} Hz) at {eff_fs} Hz",
                cfg.air_fc_hz
            );
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    fn from_raw(b: [f64; 3], a: [f64; 3]) -> Self {
        let a0 = a[0];
        Self {
            b0: b[0] / a0,
            b1: b[1] / a0,
            b2: b[2] / a0,
            a1: a[1] / a0,
            a2: a[2] / a0,
        }
    }

    fn process_in_place(&self, x: &mut [f64]) {
        let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
        for slot in x.iter_mut() {
            let xn = *slot;
            let yn = self.b0 * xn + z1;
            z1 = self.b1 * xn - self.a1 * yn + z2;
            z2 = self.b2 * xn - self.a2 * yn;
            *slot = yn;
        }
    }

    fn process(&self, x: &[f64]) -> Vec<f64> {
        let mut out = x.to_vec();
        self.process_in_place(&mut out);
        out
    }

    fn butterworth_allpass_2nd(fs: usize, fc: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs as f64;
        let cw = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        Self::from_raw(
            [1.0 - alpha, -2.0 * cw, 1.0 + alpha],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    fn butterworth_lpf(fs: usize, fc: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs as f64;
        let cw = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        Self::from_raw(
            [(1.0 - cw) * 0.5, 1.0 - cw, (1.0 - cw) * 0.5],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    fn butterworth_hpf(fs: usize, fc: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs as f64;
        let cw = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        Self::from_raw(
            [(1.0 + cw) * 0.5, -(1.0 + cw), (1.0 + cw) * 0.5],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    fn rbj_peaking(fs: usize, fc: f64, q: f64, gain_db: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs as f64;
        let alpha = w0.sin() / (2.0 * q);
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let cw = w0.cos();
        Self::from_raw(
            [1.0 + alpha * a_lin, -2.0 * cw, 1.0 - alpha * a_lin],
            [1.0 + alpha / a_lin, -2.0 * cw, 1.0 - alpha / a_lin],
        )
    }

    fn rbj_bandpass(fs: usize, fc: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs as f64;
        let alpha = w0.sin() / (2.0 * q);
        let cw = w0.cos();
        Self::from_raw([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * cw, 1.0 - alpha])
    }

    fn rbj_high_shelf(fs: usize, fc: f64, gain_db: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs as f64;
        let cw = w0.cos();
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let sq_a = 2.0 * a_lin.sqrt() * (w0.sin() * 0.5 * SQRT_2);
        Self::from_raw(
            [
                a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw + sq_a),
                -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cw),
                a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw - sq_a),
            ],
            [
                (a_lin + 1.0) - (a_lin - 1.0) * cw + sq_a,
                2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cw),
                (a_lin + 1.0) - (a_lin - 1.0) * cw - sq_a,
            ],
        )
    }
}

fn dc_block_in_place(x: &mut [f64], pole_r: f64) {
    let (mut x_prev, mut y_prev) = (0.0_f64, 0.0_f64);
    for slot in x.iter_mut() {
        let xn = *slot;
        let yn = xn - x_prev + pole_r * y_prev;
        x_prev = xn;
        y_prev = yn;
        *slot = yn;
    }
}

fn dc_block(x: &[f64], pole_r: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    dc_block_in_place(&mut out, pole_r);
    out
}

/// Designs and caches a normalized Blackman-windowed lowpass sinc kernel for
/// `factor`-x polyphase interpolation / decimation.
fn cached_sinc_fir_kernel(factor: usize, half_lobes: usize) -> Arc<[f64]> {
    type SincKernelCache = Mutex<HashMap<(usize, usize), Arc<[f64]>>>;
    static KERNEL_CACHE: OnceLock<SincKernelCache> = OnceLock::new();
    let cache = KERNEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (factor, half_lobes);
    if let Ok(guard) = cache.lock()
        && let Some(existing) = guard.get(&key)
    {
        return Arc::clone(existing);
    }
    let half = factor * half_lobes;
    let len = 2 * half + 1;
    let cutoff = 0.90 / factor as f64;
    let mut h = Vec::with_capacity(len);
    let mut sum = 0.0_f64;
    for i in 0..len {
        let m = i as f64 - half as f64;
        let sinc = if m.abs() < 1e-12 {
            1.0
        } else {
            let arg = PI * cutoff * m;
            arg.sin() / arg
        };
        let w = 0.42 - 0.50 * (2.0 * PI * i as f64 / (len - 1) as f64).cos()
            + 0.08 * (4.0 * PI * i as f64 / (len - 1) as f64).cos();
        let val = sinc * w;
        h.push(val);
        sum += val;
    }
    for v in &mut h {
        *v /= sum;
    }
    let arc: Arc<[f64]> = Arc::from(h);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

fn upsample_poly(x: &[f64], factor: usize) -> Vec<f64> {
    let half_lobes = 6;
    let h = cached_sinc_fir_kernel(factor, half_lobes);
    let half = (h.len() - 1) / 2;
    let n = x.len();
    let mut out = vec![0.0_f64; n * factor];
    for (idx, slot) in out.iter_mut().enumerate() {
        let phase = idx % factor;
        let mut acc = 0.0_f64;
        let mut tap = (half + phase) % factor;
        while tap < h.len() {
            let raw_k = idx as isize + half as isize - tap as isize;
            if raw_k >= 0 {
                let k = (raw_k as usize) / factor;
                if k < n {
                    acc += x[k] * h[tap];
                }
            }
            tap += factor;
        }
        *slot = acc * factor as f64;
    }
    out
}

fn downsample_poly(x_os: &[f64], factor: usize, out_len: usize) -> Vec<f64> {
    let half_lobes = 6;
    let h = cached_sinc_fir_kernel(factor, half_lobes);
    let half = (h.len() - 1) / 2;
    let n_os = x_os.len();
    let mut out = vec![0.0_f64; out_len];
    for (k, slot) in out.iter_mut().enumerate() {
        let center = (k * factor) as isize;
        let mut acc = 0.0_f64;
        for (tap, &coeff) in h.iter().enumerate() {
            let pos = center + tap as isize - half as isize;
            if pos >= 0 && (pos as usize) < n_os {
                acc += x_os[pos as usize] * coeff;
            }
        }
        *slot = acc;
    }
    out
}

fn lr4_split(x: &[f64], fs: usize, fc: f64) -> (Vec<f64>, Vec<f64>) {
    let lp = Biquad::butterworth_lpf(fs, fc);
    let hp = Biquad::butterworth_hpf(fs, fc);
    let mut lo = x.to_vec();
    lp.process_in_place(&mut lo);
    lp.process_in_place(&mut lo);
    let mut hi = x.to_vec();
    hp.process_in_place(&mut hi);
    hp.process_in_place(&mut hi);
    (lo, hi)
}

fn stage1_linear_prep(x: &[f64], fs: usize, dc_r: f64, hpf_fc: f64) -> Vec<f64> {
    let mut out = dc_block(x, dc_r);
    Biquad::butterworth_hpf(fs, hpf_fc).process_in_place(&mut out);
    out
}

fn stage3_deesser(
    x: &[f64],
    fs: usize,
    thresh_db: f64,
    ratio: f64,
    max_gr_db: f64,
    la_ms: f64,
) -> Vec<f64> {
    if max_gr_db.abs() < 1e-9 {
        return x.to_vec();
    }
    let fc = (DEESS_F_LO_HZ * DEESS_F_HI_HZ).sqrt();
    let q = fc / (DEESS_F_HI_HZ - DEESS_F_LO_HZ);
    let x_sc = Biquad::rbj_bandpass(fs, fc, q).process(x);

    let a_atk = (-1.0 / (fs as f64 * 0.001)).exp();
    let a_rel = (-1.0 / (fs as f64 * 0.025)).exp();
    let mut env = 0.0_f64;
    let mut g_de = Vec::with_capacity(x.len());
    for &s in &x_sc {
        let m = s.abs();
        let c = if m > env { a_atk } else { a_rel };
        env = c * env + (1.0 - c) * m;
        let lvl = 20.0 * env.max(EPS_FLOOR).log10();
        let gr = ((thresh_db - lvl) * (1.0 - 1.0 / ratio)).clamp(max_gr_db, 0.0);
        g_de.push(10.0_f64.powf(gr / 20.0));
    }

    let la = ((fs as f64 * la_ms * 1e-3).round() as usize).max(1);
    let mut out = vec![0.0_f64; x.len()];
    for n in la..x.len() {
        out[n] = x[n - la] * g_de[n];
    }
    out
}

fn stage5_lr4_warming(x: &[f64], fs: usize, cfg: &OrchConfig) -> Vec<f64> {
    if cfg.shaper_mode == ShaperMode::Bypass {
        return x.to_vec();
    }
    let (mut lo_b, rest_b) = lr4_split(x, fs, cfg.xo_lo_hz);
    let (core_b, hi_b) = lr4_split(&rest_b, fs, cfg.xo_hi_hz);
    // Match the 360-degree phase rotation of the 4 kHz LR4 split on the low band.
    Biquad::butterworth_allpass_2nd(fs, cfg.xo_hi_hz).process_in_place(&mut lo_b);
    let mut core_os = upsample_poly(&core_b, 4);
    match cfg.shaper_mode {
        ShaperMode::PolyH2H3 => {
            let lim = 1.2_f64.min(1.0 / (3.0 * cfg.poly_a3).sqrt());
            for s in &mut core_os {
                let xc = s.clamp(-lim, lim);
                *s = xc + cfg.poly_a2 * xc * xc - cfg.poly_a3 * xc * xc * xc;
            }
        }
        ShaperMode::AsymTanh => {
            let tb = cfg.sat_b.tanh();
            let norm = cfg.sat_g * (1.0 - tb * tb);
            for s in &mut core_os {
                *s = ((cfg.sat_g * *s + cfg.sat_b).tanh() - tb) / norm;
            }
        }
        ShaperMode::Bypass => {}
    }
    let mut sh = downsample_poly(&core_os, 4, core_b.len());
    let post_r = (-2.0 * PI * cfg.f_dc_post_hz / fs as f64).exp();
    dc_block_in_place(&mut sh, post_r);
    let dry = 1.0 - cfg.warm_wet_mix;
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(lo_b[i] + dry * core_b[i] + cfg.warm_wet_mix * sh[i] + hi_b[i]);
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "compressor parameters mirror SPEC-DSP-ORCH-001 Section 6"
)]
fn soft_knee_comp(
    x: &[f64],
    fs: usize,
    thresh_db: f64,
    ratio: f64,
    knee_db: f64,
    atk_ms: f64,
    rel_ms: f64,
    rms_mode: bool,
) -> Vec<f64> {
    let a_atk = (-1.0 / (fs as f64 * atk_ms * 1e-3)).exp();
    let a_rel = (-1.0 / (fs as f64 * rel_ms * 1e-3)).exp();
    let half_w = 0.5 * knee_db;
    let mut env = 0.0_f64;
    let mut out = Vec::with_capacity(x.len());
    for &s in x {
        let det = if rms_mode { s * s } else { s.abs() };
        let c = if det > env { a_atk } else { a_rel };
        env = c * env + (1.0 - c) * det;
        let lvl = if rms_mode {
            10.0 * env.max(EPS_FLOOR).log10()
        } else {
            20.0 * env.max(EPS_FLOOR).log10()
        };
        let over = lvl - thresh_db;
        let gr = if over <= -half_w {
            0.0
        } else if knee_db > 0.0 && over < half_w {
            -((1.0 - 1.0 / ratio) * (over + half_w).powi(2)) / (2.0 * knee_db)
        } else {
            -(1.0 - 1.0 / ratio) * over
        };
        out.push(s * 10.0_f64.powf(gr / 20.0));
    }
    out
}

fn stage6_dynamics(x: &[f64], fs: usize, cfg: &OrchConfig) -> Vec<f64> {
    let post_fet = if cfg.fet_enable {
        soft_knee_comp(
            x,
            fs,
            cfg.fet_thresh_db,
            cfg.fet_ratio,
            cfg.fet_knee_db,
            cfg.fet_atk_ms,
            cfg.fet_rel_ms,
            false,
        )
    } else {
        x.to_vec()
    };
    let opto = soft_knee_comp(
        &post_fet,
        fs,
        cfg.opto_thresh_db,
        cfg.opto_ratio,
        cfg.opto_knee_db,
        cfg.opto_atk_ms,
        cfg.opto_rel_ms,
        true,
    );
    if cfg.par_blend <= 0.0 {
        return opto;
    }
    let ny = soft_knee_comp(
        &opto,
        fs,
        cfg.fet_thresh_db - 6.0,
        8.0,
        2.0,
        0.5,
        30.0,
        false,
    );
    opto.iter()
        .zip(ny.iter())
        .map(|(&a, &b)| (1.0 - cfg.par_blend) * a + cfg.par_blend * b)
        .collect()
}

fn stage7_air_and_ir(x: &[f64], fs: usize, cfg: &OrchConfig) -> Vec<f64> {
    let mut sig = x.to_vec();
    if cfg.air_enable && cfg.air_gain_db > 0.0 {
        Biquad::rbj_high_shelf(fs, cfg.air_fc_hz, cfg.air_gain_db).process_in_place(&mut sig);
    }
    if cfg.ir_wet <= 0.0 {
        return sig;
    }
    let ir = cached_micro_ambience_ir(fs);
    let ir_len = ir.len();
    let dry = 1.0 - cfg.ir_wet;
    let mut out = vec![0.0_f64; sig.len()];
    for n in 0..sig.len() {
        let mut wet = 0.0_f64;
        let max_k = ir_len.min(n + 1);
        for k in 1..max_k {
            wet += sig[n - k] * ir[k];
        }
        out[n] = dry * sig[n] + cfg.ir_wet * wet;
    }
    sig.copy_from_slice(&out);
    sig
}

fn cached_micro_ambience_ir(fs: usize) -> Arc<[f64]> {
    static IR_CACHE: OnceLock<Mutex<HashMap<usize, Arc<[f64]>>>> = OnceLock::new();
    let cache = IR_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(existing) = guard.get(&fs)
    {
        return Arc::clone(existing);
    }
    let ir_len = ((0.018 * fs as f64).round() as usize).max(2);
    let mut ir = vec![0.0_f64; ir_len];
    let mut rng = Pcg32::with_seed(0x5EED_0017_u64);
    let mut norm_sq = 0.0_f64;
    for (i, slot) in ir.iter_mut().enumerate().skip(1) {
        let z: f64 = StandardNormal.sample(&mut rng);
        let decay = (-(i as f64 / fs as f64) / 0.004).exp();
        let v = z * decay;
        *slot = v;
        norm_sq += v * v;
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(EPS_FLOOR);
    for v in &mut ir {
        *v *= inv_norm;
    }
    let arc: Arc<[f64]> = Arc::from(ir);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(fs, Arc::clone(&arc));
    }
    arc
}

fn k_weight_biquads(fs: usize) -> (Biquad, Biquad) {
    match fs {
        24_000 => (
            Biquad::from_raw(
                [
                    1.487_900_220_962_28,
                    -2.246_205_468_141_14,
                    0.904_909_123_246_44,
                ],
                [1.0, -1.390_234_605_192_82, 0.536_838_481_260_40],
            ),
            Biquad::from_raw(
                [1.0, -2.0, 1.0],
                [1.0, -1.980_144_126_228_93, 0.980_242_817_859_28],
            ),
        ),
        44_100 => (
            Biquad::from_raw(
                [
                    1.530_841_230_050_35,
                    -2.650_979_995_154_73,
                    1.169_079_079_921_59,
                ],
                [1.0, -1.663_655_113_256_02, 0.712_595_428_073_23],
            ),
            Biquad::from_raw(
                [1.0, -2.0, 1.0],
                [1.0, -1.989_169_673_629_80, 0.989_199_035_787_04],
            ),
        ),
        _ => (
            Biquad::from_raw(
                [
                    1.535_124_859_586_97,
                    -2.691_696_189_406_38,
                    1.198_392_810_852_85,
                ],
                [1.0, -1.690_659_293_182_41, 0.732_480_774_215_85],
            ),
            Biquad::from_raw(
                [1.0, -2.0, 1.0],
                [1.0, -1.990_047_454_833_98, 0.990_072_250_366_21],
            ),
        ),
    }
}

fn integrated_lufs(x: &[f64], fs: usize) -> f64 {
    let (s1, s2) = k_weight_biquads(fs);
    let mut y = x.to_vec();
    s1.process_in_place(&mut y);
    s2.process_in_place(&mut y);
    let blk = (0.4 * fs as f64).round() as usize;
    let hop = (0.1 * fs as f64).round() as usize;
    if y.len() < blk {
        let z_s = y.iter().map(|v| v * v).sum::<f64>() / y.len().max(1) as f64;
        return if z_s <= EPS_FLOOR {
            f64::NEG_INFINITY
        } else {
            -0.691 + 10.0 * z_s.log10()
        };
    }

    let mut z_vals = Vec::new();
    let mut start = 0usize;
    while start + blk <= y.len() {
        let mean_sq = y[start..start + blk].iter().map(|v| v * v).sum::<f64>() / blk as f64;
        z_vals.push(mean_sq);
        start += hop;
    }

    let mut abs_sum = 0.0_f64;
    let mut abs_cnt = 0usize;
    for &z in &z_vals {
        let lk = -0.691 + 10.0 * z.max(EPS_FLOOR).log10();
        if lk > BS1770_ABS_GATE_LKFS {
            abs_sum += z;
            abs_cnt += 1;
        }
    }
    if abs_cnt == 0 {
        return f64::NEG_INFINITY;
    }
    let gamma_r = -0.691 + 10.0 * (abs_sum / abs_cnt as f64).log10() + BS1770_REL_GATE_LU;
    let thresh = BS1770_ABS_GATE_LKFS.max(gamma_r);

    let mut rel_sum = 0.0_f64;
    let mut rel_cnt = 0usize;
    for &z in &z_vals {
        let lk = -0.691 + 10.0 * z.max(EPS_FLOOR).log10();
        if lk > thresh {
            rel_sum += z;
            rel_cnt += 1;
        }
    }
    if rel_cnt == 0 {
        f64::NEG_INFINITY
    } else {
        -0.691 + 10.0 * (rel_sum / rel_cnt as f64).log10()
    }
}

fn measure_true_peak_dbtp(x: &[f64]) -> f64 {
    let x_os = upsample_poly(x, LIM_OS_FACTOR);
    let pk = x_os.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    20.0 * pk.max(EPS_FLOOR).log10()
}

/// Slot S9: `4x` lookahead true-peak limiter using an `O(N)` monotonic deque.
fn stage9_true_peak_limiter(x: &[f64], fs: usize, cfg: &OrchConfig) -> (Vec<f64>, f64) {
    let n = x.len();
    let ceil_lin = 10.0_f64.powf(cfg.tp_ceiling_dbtp / 20.0);
    let x_os = upsample_poly(x, LIM_OS_FACTOR);
    let mut req_g = Vec::with_capacity(n);
    for k in 0..n {
        let base = k * LIM_OS_FACTOR;
        let pk = x_os[base..base + LIM_OS_FACTOR]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        req_g.push((ceil_lin / pk.max(EPS_FLOOR)).min(1.0));
    }

    let la = ((fs as f64 * cfg.lim_la_ms * 1e-3).round() as usize).max(1);
    let a_rl = (-1.0 / (fs as f64 * cfg.lim_rel_ms * 1e-3)).exp();

    let mut dq: VecDeque<(usize, f64)> = VecDeque::with_capacity(la + 2);
    let mut g_env = Vec::with_capacity(n);
    let mut g_cur = 1.0_f64;
    for (i, &rg) in req_g.iter().enumerate() {
        while dq.back().is_some_and(|&(_, v)| v >= rg) {
            dq.pop_back();
        }
        dq.push_back((i, rg));
        if dq.front().is_some_and(|&(idx, _)| idx + la < i) {
            dq.pop_front();
        }
        let w_min = dq.front().map_or(1.0, |&(_, v)| v);
        g_cur = if w_min < g_cur {
            w_min
        } else {
            a_rl * g_cur + (1.0 - a_rl) * w_min
        };
        g_env.push(g_cur);
    }

    // Moving-average smoothing of length `la` centered on `g_env`.
    let half = la / 2;
    let mut prefix = vec![0.0_f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + g_env[i];
    }
    let mut out = vec![0.0_f64; n];
    let mut min_gain = 1.0_f64;
    for i in la..n {
        let lo = i.saturating_sub(half);
        let hi = (lo + la).min(n);
        let win_len = (hi - lo).max(1) as f64;
        let g_sm = (prefix[hi] - prefix[lo]) / win_len;
        let g = g_env[i].min(g_sm);
        if g < min_gain {
            min_gain = g;
        }
        out[i] = x[i - la] * g;
    }

    let gr_db = 20.0 * min_gain.max(EPS_FLOOR).log10();
    (out, gr_db)
}

fn apply_edge_fades(x: &mut [f64], fs: usize) {
    let fade_in = ((fs as f64 * 0.005).round() as usize).min(x.len() / 2);
    for (i, sample) in x[..fade_in].iter_mut().enumerate() {
        let t = i as f64 / fade_in.max(1) as f64;
        *sample *= 0.5 * (1.0 - (PI * t).cos());
    }
    let fade_out = ((fs as f64 * 0.010).round() as usize).min(x.len() / 2);
    let n = x.len();
    for (i, sample) in x[n - fade_out..].iter_mut().enumerate() {
        let t = (i + 1) as f64 / fade_out.max(1) as f64;
        *sample *= 0.5 * (1.0 + (PI * t).cos());
    }
}

/// Applies the unified 10-slot `SPEC-DSP-ORCH-001` (Rev 1.0.0) vocal & TTS
/// pipeline to a mono PCM segment in place.
///
/// Returns `(peak_before, peak_after, limiter_max_gr_db)`.
///
/// # Errors
///
/// Returns an error if `pcm` is empty, non-finite, near-silent, or `sample_rate`
/// is not in `{24000, 44100, 48000} Hz`.
pub fn polish_playback_segment_with_profile(
    pcm: &mut [f32],
    sample_rate: usize,
    profile: MasterProfile,
) -> Result<(f32, f32, f32)> {
    if pcm.is_empty() {
        bail!("Cannot master an empty audio buffer");
    }
    if pcm.iter().any(|s| !s.is_finite()) {
        bail!("Synthesis produced NaN or infinite audio samples");
    }
    let cfg = OrchConfig::preset(profile, sample_rate)?;
    let peak_before = pcm.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    if peak_before < 1e-5 {
        bail!("Synthesis produced near-silent audio (peak={peak_before:.2e})");
    }

    if profile == MasterProfile::RawClone {
        // Transparent clone-fidelity path: DC block + linear -18.0 LUFS + -1.5 dBTP guard only.
        let mut sig: Vec<f64> = pcm.iter().map(|&v| f64::from(v)).collect();
        dc_block_in_place(&mut sig, cfg.dc_pole_r);
        let lufs_pre = integrated_lufs(&sig, sample_rate);
        let trim_db = if lufs_pre.is_finite() {
            (cfg.target_lufs - lufs_pre).clamp(-18.0, 6.0)
        } else {
            0.0
        };
        let trim_lin = 10.0_f64.powf(trim_db / 20.0);
        for s in &mut sig {
            *s *= trim_lin;
        }
        let lim_la = ((sample_rate as f64 * cfg.lim_la_ms * 1e-3).round() as usize).max(1);
        let final_len = sig.len();
        sig.extend(std::iter::repeat_n(0.0_f64, lim_la));
        let (limited, gr_db) = stage9_true_peak_limiter(&sig, sample_rate, &cfg);
        let mut aligned = limited[lim_la..lim_la + final_len].to_vec();
        if gr_db < -1e-6 {
            let tp_post = measure_true_peak_dbtp(&aligned);
            if tp_post > cfg.tp_ceiling_dbtp {
                let safety = 10.0_f64.powf((cfg.tp_ceiling_dbtp - tp_post) / 20.0);
                for s in &mut aligned {
                    *s *= safety;
                }
            }
        }
        apply_edge_fades(&mut aligned, sample_rate);
        let mut peak_after = 0.0_f32;
        for (dst, &val) in pcm.iter_mut().zip(aligned.iter()) {
            let f = val as f32;
            if f.abs() > peak_after {
                peak_after = f.abs();
            }
            *dst = f;
        }
        return Ok((peak_before, peak_after, gr_db as f32));
    }

    // S0: 24 kHz -> 48 kHz bridge when Slot S5 warming is active
    let warming_active = cfg.shaper_mode != ShaperMode::Bypass;
    let bridged = sample_rate < 44_100 && warming_active;
    let eff_fs = if bridged { 48_000 } else { sample_rate };

    let input_f64: Vec<f64> = pcm.iter().map(|&v| f64::from(v)).collect();
    let bridged_sig = if bridged {
        upsample_poly(&input_f64, 2)
    } else {
        input_f64
    };
    let orig_eff_len = bridged_sig.len();

    // Causal tail padding for S3 lookahead before optional 48 -> 24 kHz decimation.
    let deess_la = if cfg.deess_max_gr_db < 0.0 {
        ((eff_fs as f64 * cfg.deess_la_ms * 1e-3).round() as usize).max(1)
    } else {
        0
    };

    let mut sig = Vec::with_capacity(orig_eff_len + deess_la);
    sig.extend_from_slice(&bridged_sig);
    sig.extend(std::iter::repeat_n(0.0_f64, deess_la));

    // S1-S3 (align S3 lookahead immediately so S4-S7 never process padded zeros)
    sig = stage1_linear_prep(&sig, eff_fs, cfg.dc_pole_r, cfg.hpf_fc_hz);
    if cfg.sub_gain_db.abs() > 1e-9 {
        Biquad::rbj_peaking(eff_fs, cfg.sub_fc_hz, cfg.sub_q, cfg.sub_gain_db)
            .process_in_place(&mut sig);
    }
    sig = stage3_deesser(
        &sig,
        eff_fs,
        cfg.deess_thresh_db,
        cfg.deess_ratio,
        cfg.deess_max_gr_db,
        cfg.deess_la_ms,
    );
    if deess_la > 0 {
        sig = sig[deess_la..deess_la + orig_eff_len].to_vec();
    }
    if cfg.tilt_slope_db_oct < 0.0 {
        Biquad::rbj_high_shelf(eff_fs, cfg.tilt_pivot_hz, cfg.tilt_slope_db_oct * 2.0)
            .process_in_place(&mut sig);
    }
    if cfg.dyn_3k5_gain_db < 0.0 {
        Biquad::rbj_peaking(eff_fs, cfg.dyn_3k5_fc_hz, 1.4, cfg.dyn_3k5_gain_db)
            .process_in_place(&mut sig);
    }
    sig = stage5_lr4_warming(&sig, eff_fs, &cfg);
    sig = stage6_dynamics(&sig, eff_fs, &cfg);
    sig = stage7_air_and_ir(&sig, eff_fs, &cfg);

    // Decimate 48 -> 24 kHz BEFORE S8/S9 so limiting sees final sample rate.
    let mut final_sig = sig;
    let final_fs = if bridged {
        final_sig = downsample_poly(&final_sig, 2, pcm.len());
        sample_rate
    } else {
        eff_fs
    };

    // S8: BS.1770-4 integrated loudness calibration at final sample rate.
    // Cap positive makeup gain at +6.0 dB on TTS/reference profiles so hushed/breathy
    // takes never drag up the noise floor; mastering profiles retain full +18.0 dB headroom.
    let max_makeup_db = match profile {
        MasterProfile::PreExtract | MasterProfile::PostGenTts | MasterProfile::RawClone => 6.0,
        MasterProfile::SpokenWord | MasterProfile::BroadcastVo | MasterProfile::MusicLead => 18.0,
    };
    let lufs_pre = integrated_lufs(&final_sig, final_fs);
    let trim_db = if lufs_pre.is_finite() {
        (cfg.target_lufs - lufs_pre).clamp(-18.0, max_makeup_db)
    } else {
        0.0
    };
    let trim_lin = 10.0_f64.powf(trim_db / 20.0);
    for s in &mut final_sig {
        *s *= trim_lin;
    }

    // S9: 4x lookahead true-peak limiter + lookahead alignment at final sample rate
    let lim_la = ((final_fs as f64 * cfg.lim_la_ms * 1e-3).round() as usize).max(1);
    let final_len = final_sig.len();
    final_sig.extend(std::iter::repeat_n(0.0_f64, lim_la));
    let (limited, gr_db) = stage9_true_peak_limiter(&final_sig, final_fs, &cfg);
    let mut aligned = limited[lim_la..lim_la + final_len].to_vec();
    if gr_db < -1e-6 {
        let tp_post = measure_true_peak_dbtp(&aligned);
        if tp_post > cfg.tp_ceiling_dbtp {
            let safety = 10.0_f64.powf((cfg.tp_ceiling_dbtp - tp_post) / 20.0);
            for s in &mut aligned {
                *s *= safety;
            }
        }
    }
    apply_edge_fades(&mut aligned, sample_rate);

    let mut peak_after = 0.0_f32;
    for (dst, &val) in pcm.iter_mut().zip(aligned.iter()) {
        let f = val as f32;
        if f.abs() > peak_after {
            peak_after = f.abs();
        }
        *dst = f;
    }
    Ok((peak_before, peak_after, gr_db as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_gen_tts_enforces_true_peak_ceiling_at_24khz() {
        let sr = 24_000;
        let mut pcm: Vec<f32> = (0..sr)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.30 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
                    + 0.12 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
                    + 0.06 * (2.0 * std::f32::consts::PI * 6200.0 * t).sin()
            })
            .collect();
        let (_pk_in, pk_out, _gr) =
            polish_playback_segment_with_profile(&mut pcm, sr, MasterProfile::PostGenTts).unwrap();
        let f64_buf: Vec<f64> = pcm.iter().map(|&v| f64::from(v)).collect();
        let tp = measure_true_peak_dbtp(&f64_buf);
        assert!(
            tp <= -1.45,
            "PostGenTts 4x true peak should stay <= -1.5 dBTP, got {tp:.2}"
        );
        assert!(pk_out <= 0.86, "peak_out should stay within -1.5 dBTP");
    }

    #[test]
    fn hpf_attenuates_sub_bass_rumble() {
        let sr = 24_000;
        let low: Vec<f64> = (0..sr)
            .map(|i| (2.0 * PI * 35.0 * i as f64 / sr as f64).sin())
            .collect();
        let mid: Vec<f64> = (0..sr)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / sr as f64).sin())
            .collect();
        let low_out = stage1_linear_prep(&low, sr, 0.9975, 80.0);
        let mid_out = stage1_linear_prep(&mid, sr, 0.9975, 80.0);
        let rms = |xs: &[f64]| {
            let tail = &xs[xs.len() / 2..];
            (tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt()
        };
        assert!(rms(&low_out) < 0.20, "35 Hz rumble should be attenuated");
        assert!(
            rms(&mid_out) > 0.65,
            "1 kHz speech tone should pass cleanly"
        );
    }

    #[test]
    fn all_five_orchestration_profiles_produce_finite_bounded_audio() {
        let sr = 24_000;
        let base: Vec<f32> = (0..sr)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        for profile in [
            MasterProfile::PreExtract,
            MasterProfile::PostGenTts,
            MasterProfile::SpokenWord,
            MasterProfile::BroadcastVo,
            MasterProfile::MusicLead,
            MasterProfile::RawClone,
        ] {
            let mut buf = base.clone();
            let (_in_pk, out_pk, _gr) =
                polish_playback_segment_with_profile(&mut buf, sr, profile).unwrap();
            assert!(buf.iter().all(|v| v.is_finite()));
            assert!(out_pk > 0.01 && out_pk <= 0.92);
        }
    }

    #[test]
    fn raw_clone_hits_target_lufs_transparently() {
        let sr = 24_000;
        // 0.15 amp sine is ~-20.1 LUFS (within RawClone's +6.0 dB makeup cap).
        let mut buf: Vec<f32> = (0..sr)
            .map(|i| 0.15 * (2.0 * std::f32::consts::PI * 500.0 * i as f32 / sr as f32).sin())
            .collect();
        let (_in_pk, out_pk, gr_db) =
            polish_playback_segment_with_profile(&mut buf, sr, MasterProfile::RawClone).unwrap();
        let f64_buf: Vec<f64> = buf.iter().map(|&v| f64::from(v)).collect();
        let lufs = integrated_lufs(&f64_buf, sr);
        assert!(
            (lufs - (-18.0)).abs() < 0.35,
            "expected ~-18.0 LUFS, got {lufs:.2}"
        );
        assert!(
            gr_db >= -0.05,
            "unexpected limiting GR on clean -18 LUFS sine: {gr_db}"
        );
        assert!(out_pk < 0.85);
    }

    #[test]
    fn lr4_allpass_phase_compensation_preserves_flat_magnitude() {
        let fs = 48_000;
        let mut cfg = OrchConfig::preset(MasterProfile::PostGenTts, fs).unwrap();
        cfg.warm_wet_mix = 0.0;
        for freq in [80.0_f64, 500.0, 2500.0, 6000.0] {
            let sig: Vec<f64> = (0..fs)
                .map(|i| 0.2 * (2.0 * PI * freq * i as f64 / fs as f64).sin())
                .collect();
            let out = stage5_lr4_warming(&sig, fs, &cfg);
            let rms = |xs: &[f64]| {
                let tail = &xs[xs.len() / 2..];
                (tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt()
            };
            let ratio = rms(&out) / rms(&sig);
            assert!(
                (ratio - 1.0).abs() < 0.03,
                "LR4 dry magnitude drift at {freq} Hz: ratio={ratio:.4}"
            );
        }
    }

    #[test]
    fn limiter_tail_has_no_boundary_attenuation() {
        let fs = 24_000;
        let cfg = OrchConfig::preset(MasterProfile::RawClone, fs).unwrap();
        let amp = 10.0_f64.powf(-12.0 / 20.0);
        let la = ((fs as f64 * cfg.lim_la_ms * 1e-3).round() as usize).max(1);
        let n = fs / 2;
        let mut x: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * PI * 440.0 * i as f64 / fs as f64).sin())
            .collect();
        x.extend(std::iter::repeat_n(0.0_f64, la));
        let (limited, gr_db) = stage9_true_peak_limiter(&x, fs, &cfg);
        assert!(
            gr_db >= -1e-6,
            "steady -12 dBFS sine should not engage limiter: {gr_db}"
        );
        let tail = &limited[la + n - 100..la + n];
        let orig_tail = &x[n - 100..n];
        for (&a, &b) in tail.iter().zip(orig_tail) {
            assert!((a - b).abs() < 1e-9, "tail sample altered: {a} vs {b}");
        }
    }
}
