#!/usr/bin/env python3
"""
vocal_pipeline_orch.py — Unified 10-Slot Orchestrator for SPEC-DSP-ORCH-001 (Rev 1.0.0).

Unifies SPEC-DSP-VOCAL-001 (Rev 0.1.0) and SPEC-DSP-VOCAL-002 (Rev 1.1.0) into a
single deduplicated 10-slot (S0-S9) mono vocal & TTS orchestration pipeline across
5 canonical profiles:
  - pre_extract  : Strictly linear TTS encoder conditioning (0.0% THD, -19 LUFS, -3 dBTP)
  - post_gen_tts : Post-synthesis TTS warming + mastering (Poly H2/H3, -16 LUFS, -1.5 dBTP)
  - spoken_word  : Podcast / dialogue vocal mastering (Asym tanh, FET->Opto, 2% IR, -16 LUFS, -3 dBTP)
  - broadcast_vo : EBU R128 broadcast voiceover (FET->Opto + 10% NY, +1 dB air, -23 LUFS, -2 dBTP)
  - music_lead   : Dense vocal presence (Asym tanh 100%, FET->Opto + 15% NY, 6% IR, -14 LUFS, -1 dBTP)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
import glob
import hashlib
import json
import math
import os
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt
import soundfile as sf

# Section 6 Consolidated Master Parameter Bounds
FS_SUPPORTED_HZ: Tuple[int, ...] = (24000, 44100, 48000)
FS_WARMING_MIN_HZ: int = 44100
FS_WARMING_BRIDGE_HZ: int = 48000
NYQUIST_GUARD_RATIO: float = 0.45

DC_POLE_R_MIN, DC_POLE_R_MAX, DC_POLE_R_NOM = 0.9950, 0.9995, 0.9975
F_DC_POST_MIN_HZ, F_DC_POST_MAX_HZ, F_DC_POST_NOM_HZ = 5.0, 20.0, 10.0
HPF_FC_MIN_HZ, HPF_FC_MAX_HZ, HPF_FC_NOM_HZ = 60.0, 100.0, 80.0
HPF_Q_BUTTERWORTH: float = 1.0 / math.sqrt(2.0)

SUB_Q_MIN, SUB_Q_MAX = 3.0, 8.0
SUB_GAIN_MIN_DB, SUB_GAIN_MAX_DB = -6.0, 0.0
DEESS_F_LO_HZ, DEESS_F_HI_HZ = 4500.0, 9000.0
DEESS_MAX_GR_DB, DEESS_LA_MIN_MS, DEESS_LA_MAX_MS = -6.0, 0.5, 2.0

TILT_SLOPE_MIN_DB_OCT, TILT_SLOPE_MAX_DB_OCT = -1.5, 0.0
TILT_PIVOT_MIN_HZ, TILT_PIVOT_MAX_HZ = 650.0, 1000.0
DYN_3K5_FC_MIN_HZ, DYN_3K5_FC_MAX_HZ = 3000.0, 5000.0
DYN_3K5_GAIN_MIN_DB, DYN_3K5_GAIN_MAX_DB = -4.0, 0.0

XO_LO_MIN_HZ, XO_LO_MAX_HZ, XO_LO_NOM_HZ = 110.0, 200.0, 150.0
XO_HI_MIN_HZ, XO_HI_MAX_HZ, XO_HI_NOM_HZ = 3000.0, 5000.0, 4000.0
SAT_G_MIN, SAT_G_MAX = 1.1, 2.5
SAT_B_MIN, SAT_B_MAX = 0.05, 0.45
POLY_A2_MIN, POLY_A2_MAX = 0.02, 0.18
POLY_A3_MIN, POLY_A3_MAX = 0.02, 0.25
WARM_WET_MIN, WARM_WET_MAX = 0.0, 1.0
SAT_OS_VALID: Tuple[int, ...] = (2, 4, 8)

FET_ATK_MIN_MS, FET_ATK_MAX_MS = 0.5, 5.0
FET_REL_MIN_MS, FET_REL_MAX_MS = 30.0, 80.0
FET_RATIO_MIN, FET_RATIO_MAX = 4.0, 8.0
OPTO_ATK_MIN_MS, OPTO_ATK_MAX_MS = 10.0, 30.0
OPTO_REL_MIN_MS, OPTO_REL_MAX_MS = 100.0, 300.0
OPTO_RATIO_MIN, OPTO_RATIO_MAX = 2.0, 3.0
PAR_BLEND_MIN, PAR_BLEND_MAX = 0.0, 0.30

AIR_FC_MIN_HZ, AIR_FC_MAX_HZ = 7500.0, 16000.0
AIR_GAIN_MIN_DB, AIR_GAIN_MAX_DB = 0.0, 3.0
IR_WET_MIN, IR_WET_MAX = 0.0, 0.08

LIM_LA_MIN_MS, LIM_LA_MAX_MS = 1.5, 5.0
LIM_REL_MIN_MS, LIM_REL_MAX_MS = 30.0, 150.0
LIM_OS_FACTOR: int = 4
TP_CEILING_MIN_DBTP, TP_CEILING_MAX_DBTP = -3.0, -1.0

BS1770_ABS_GATE_LKFS, BS1770_REL_GATE_LU = -70.0, -10.0
AB_LOUDNESS_TOL_DB: float = 0.1
EPS_FLOOR: float = 1e-12

# ITU-R BS.1770-4 bilinear K-weighting tables (SPEC-DSP-VOCAL-002 Section 4)
K_WEIGHT_TABLE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
    24000: (
        np.array([1.48790022096228, -2.24620546814114, 0.90490912324644]),
        np.array([1.0, -1.39023460519282, 0.53683848126040]),
        np.array([1.0, -2.0, 1.0]),
        np.array([1.0, -1.98014412622893, 0.98024281785928]),
    ),
    44100: (
        np.array([1.53084123005035, -2.65097999515473, 1.16907907992159]),
        np.array([1.0, -1.66365511325602, 0.71259542807323]),
        np.array([1.0, -2.0, 1.0]),
        np.array([1.0, -1.98916967362980, 0.98919903578704]),
    ),
    48000: (
        np.array([1.53512485958697, -2.69169618940638, 1.19839281085285]),
        np.array([1.0, -1.69065929318241, 0.73248077421585]),
        np.array([1.0, -2.0, 1.0]),
        np.array([1.0, -1.99004745483398, 0.99007225036621]),
    ),
}


class OrchestrationProfile(Enum):
    """Canonical routing profiles defined in SPEC-DSP-ORCH-001."""

    PRE_EXTRACT = "pre_extract"
    POST_GEN_TTS = "post_gen_tts"
    SPOKEN_WORD = "spoken_word"
    BROADCAST_VO = "broadcast_vo"
    MUSIC_LEAD = "music_lead"


class ShaperMode(Enum):
    """Slot S5 core-band waveshaper topologies."""

    BYPASS = "bypass"
    POLY_H2_H3 = "poly_h2_h3"
    ASYM_TANH = "asym_tanh"


@dataclass(frozen=True)
class OrchestrationConfig:
    """Immutable parameter configuration for Slots S0-S9."""

    profile: OrchestrationProfile
    fs_hz: int = FS_WARMING_BRIDGE_HZ
    dc_pole_r: float = DC_POLE_R_NOM
    hpf_fc_hz: float = HPF_FC_NOM_HZ
    sub_fc_hz: float = 350.0
    sub_q: float = 4.5
    sub_gain_db: float = 0.0
    deess_thresh_db: float = -22.0
    deess_ratio: float = 4.0
    deess_max_gr_db: float = 0.0
    deess_la_ms: float = 1.0
    tilt_slope_db_oct: float = 0.0
    tilt_pivot_hz: float = 800.0
    dyn_3k5_fc_hz: float = 3800.0
    dyn_3k5_gain_db: float = 0.0
    shaper_mode: ShaperMode = ShaperMode.BYPASS
    xo_lo_hz: float = XO_LO_NOM_HZ
    xo_hi_hz: float = XO_HI_NOM_HZ
    sat_g: float = 1.6
    sat_b: float = 0.25
    poly_a2: float = 0.08
    poly_a3: float = 0.06
    sat_os_factor: int = 4
    f_dc_post_hz: float = F_DC_POST_NOM_HZ
    warm_wet_mix: float = 0.0
    fet_enable: bool = False
    fet_thresh_db: float = -18.0
    fet_ratio: float = 4.0
    fet_knee_db: float = 4.0
    fet_atk_ms: float = 1.5
    fet_rel_ms: float = 50.0
    opto_thresh_db: float = -22.0
    opto_ratio: float = 2.5
    opto_knee_db: float = 6.0
    opto_atk_ms: float = 15.0
    opto_rel_ms: float = 180.0
    par_blend: float = 0.0
    air_enable: bool = False
    air_fc_hz: float = 12000.0
    air_gain_db: float = 0.0
    ir_wet: float = 0.0
    target_lufs: float = -19.0
    tp_ceiling_dbtp: float = -3.0
    lim_la_ms: float = 2.0
    lim_rel_ms: float = 60.0
    output_bits: int = 24


def validate_orchestration(cfg: OrchestrationConfig) -> None:
    """Enforce Section 6 bounds, Nyquist guards, and PRE_EXTRACT linear purity."""
    if cfg.fs_hz not in FS_SUPPORTED_HZ:
        raise ValueError(f"fs_hz={cfg.fs_hz} Hz unsupported; must be in {FS_SUPPORTED_HZ} Hz.")
    warming_active = cfg.shaper_mode != ShaperMode.BYPASS
    eff_fs = (
        FS_WARMING_BRIDGE_HZ
        if (cfg.fs_hz < FS_WARMING_MIN_HZ and warming_active)
        else cfg.fs_hz
    )
    nyq_guard_hz = NYQUIST_GUARD_RATIO * eff_fs

    if not (DC_POLE_R_MIN <= cfg.dc_pole_r <= DC_POLE_R_MAX):
        raise ValueError(f"dc_pole_r={cfg.dc_pole_r} outside [{DC_POLE_R_MIN}, {DC_POLE_R_MAX}].")
    if not (HPF_FC_MIN_HZ <= cfg.hpf_fc_hz <= HPF_FC_MAX_HZ):
        raise ValueError(f"hpf_fc_hz={cfg.hpf_fc_hz} Hz outside [60.0, 100.0] Hz.")
    if not (0.0 < cfg.sub_fc_hz <= nyq_guard_hz):
        raise ValueError(f"sub_fc_hz={cfg.sub_fc_hz} Hz exceeds Nyquist guard ({nyq_guard_hz:.1f} Hz).")
    if not (SUB_Q_MIN <= cfg.sub_q <= SUB_Q_MAX):
        raise ValueError(f"sub_q={cfg.sub_q} outside [3.0, 8.0].")
    if not (SUB_GAIN_MIN_DB <= cfg.sub_gain_db <= SUB_GAIN_MAX_DB):
        raise ValueError(f"sub_gain_db={cfg.sub_gain_db} dB outside [-6.0, 0.0] dB.")
    if not (DEESS_MAX_GR_DB <= cfg.deess_max_gr_db <= 0.0):
        raise ValueError(f"deess_max_gr_db={cfg.deess_max_gr_db} dB outside [-6.0, 0.0] dB.")
    if not (DEESS_LA_MIN_MS <= cfg.deess_la_ms <= DEESS_LA_MAX_MS):
        raise ValueError(f"deess_la_ms={cfg.deess_la_ms} ms outside [0.5, 2.0] ms.")
    if not (TILT_SLOPE_MIN_DB_OCT <= cfg.tilt_slope_db_oct <= TILT_SLOPE_MAX_DB_OCT):
        raise ValueError(f"tilt_slope_db_oct={cfg.tilt_slope_db_oct} outside [-1.5, 0.0] dB/oct.")
    if not (TILT_PIVOT_MIN_HZ <= cfg.tilt_pivot_hz <= TILT_PIVOT_MAX_HZ):
        raise ValueError(f"tilt_pivot_hz={cfg.tilt_pivot_hz} Hz outside [650.0, 1000.0] Hz.")
    if not (DYN_3K5_FC_MIN_HZ <= cfg.dyn_3k5_fc_hz <= DYN_3K5_FC_MAX_HZ):
        raise ValueError(f"dyn_3k5_fc_hz={cfg.dyn_3k5_fc_hz} Hz outside [3000.0, 5000.0] Hz.")
    if not (DYN_3K5_GAIN_MIN_DB <= cfg.dyn_3k5_gain_db <= DYN_3K5_GAIN_MAX_DB):
        raise ValueError(f"dyn_3k5_gain_db={cfg.dyn_3k5_gain_db} dB outside [-4.0, 0.0] dB.")

    if warming_active:
        if not (XO_LO_MIN_HZ <= cfg.xo_lo_hz <= XO_LO_MAX_HZ):
            raise ValueError(f"xo_lo_hz={cfg.xo_lo_hz} Hz outside [110.0, 200.0] Hz.")
        if not (XO_HI_MIN_HZ <= cfg.xo_hi_hz <= XO_HI_MAX_HZ):
            raise ValueError(f"xo_hi_hz={cfg.xo_hi_hz} Hz outside [3000.0, 5000.0] Hz.")
        if cfg.sat_os_factor not in SAT_OS_VALID:
            raise ValueError(f"sat_os_factor={cfg.sat_os_factor} not in {SAT_OS_VALID}.")
        if not (F_DC_POST_MIN_HZ <= cfg.f_dc_post_hz <= F_DC_POST_MAX_HZ):
            raise ValueError(f"f_dc_post_hz={cfg.f_dc_post_hz} Hz outside [5.0, 20.0] Hz.")
        if not (WARM_WET_MIN < cfg.warm_wet_mix <= WARM_WET_MAX):
            raise ValueError(f"warm_wet_mix={cfg.warm_wet_mix} outside (0.0, 1.0].")
        if cfg.shaper_mode == ShaperMode.ASYM_TANH:
            if not (SAT_G_MIN <= cfg.sat_g <= SAT_G_MAX) or not (SAT_B_MIN <= cfg.sat_b <= SAT_B_MAX):
                raise ValueError("Asym tanh g/b outside rated bounds.")
        elif cfg.shaper_mode == ShaperMode.POLY_H2_H3:
            if not (POLY_A2_MIN <= cfg.poly_a2 <= POLY_A2_MAX) or not (
                POLY_A3_MIN <= cfg.poly_a3 <= POLY_A3_MAX
            ):
                raise ValueError("Polynomial a_2/a_3 outside rated bounds.")

    if not (OPTO_ATK_MIN_MS <= cfg.opto_atk_ms <= OPTO_ATK_MAX_MS):
        raise ValueError("opto_atk_ms outside [10.0, 30.0] ms.")
    if not (OPTO_REL_MIN_MS <= cfg.opto_rel_ms <= OPTO_REL_MAX_MS):
        raise ValueError("opto_rel_ms outside [100.0, 300.0] ms.")
    if not (OPTO_RATIO_MIN <= cfg.opto_ratio <= OPTO_RATIO_MAX):
        raise ValueError("opto_ratio outside [2.0, 3.0].")
    if not (PAR_BLEND_MIN <= cfg.par_blend <= PAR_BLEND_MAX):
        raise ValueError("par_blend outside [0.0, 0.30].")
    if cfg.fet_enable:
        if not (FET_ATK_MIN_MS <= cfg.fet_atk_ms <= FET_ATK_MAX_MS):
            raise ValueError("fet_atk_ms outside [0.5, 5.0] ms.")
        if not (FET_REL_MIN_MS <= cfg.fet_rel_ms <= FET_REL_MAX_MS):
            raise ValueError("fet_rel_ms outside [30.0, 80.0] ms.")
        if not (FET_RATIO_MIN <= cfg.fet_ratio <= FET_RATIO_MAX):
            raise ValueError("fet_ratio outside [4.0, 8.0].")
    if cfg.air_enable:
        max_air_hz = min(AIR_FC_MAX_HZ, nyq_guard_hz)
        if not (AIR_FC_MIN_HZ <= cfg.air_fc_hz <= max_air_hz):
            raise ValueError(f"air_fc_hz={cfg.air_fc_hz} Hz outside [{AIR_FC_MIN_HZ:.1f}, {max_air_hz:.1f}] Hz.")
        if not (AIR_GAIN_MIN_DB <= cfg.air_gain_db <= AIR_GAIN_MAX_DB):
            raise ValueError("air_gain_db outside [0.0, 3.0] dB.")
    if not (IR_WET_MIN <= cfg.ir_wet <= IR_WET_MAX):
        raise ValueError("ir_wet outside [0.0, 0.08].")
    if not (TP_CEILING_MIN_DBTP <= cfg.tp_ceiling_dbtp <= TP_CEILING_MAX_DBTP):
        raise ValueError("tp_ceiling_dbtp outside [-3.0, -1.0] dBTP.")
    if not (LIM_LA_MIN_MS <= cfg.lim_la_ms <= LIM_LA_MAX_MS):
        raise ValueError("lim_la_ms outside [1.5, 5.0] ms.")
    if not (LIM_REL_MIN_MS <= cfg.lim_rel_ms <= LIM_REL_MAX_MS):
        raise ValueError("lim_rel_ms outside [30.0, 150.0] ms.")
    if cfg.output_bits not in (16, 24, 32):
        raise ValueError("output_bits must be 16, 24, or 32.")

    if cfg.profile == OrchestrationProfile.PRE_EXTRACT:
        if any(
            (
                cfg.sub_gain_db != 0.0,
                cfg.deess_max_gr_db != 0.0,
                cfg.tilt_slope_db_oct != 0.0,
                cfg.dyn_3k5_gain_db != 0.0,
                cfg.shaper_mode != ShaperMode.BYPASS,
                cfg.fet_enable,
                cfg.par_blend != 0.0,
                cfg.air_enable,
                cfg.ir_wet != 0.0,
            )
        ):
            raise ValueError(
                "PRE_EXTRACT forbids EQ, de-esser, tilt, saturation, FET, NY blend, air shelf, and IR."
            )


def route_profile(
    profile: OrchestrationProfile, fs_hz: int = FS_WARMING_BRIDGE_HZ
) -> OrchestrationConfig:
    """Return a validated canonical OrchestrationConfig for the requested profile."""
    if profile == OrchestrationProfile.PRE_EXTRACT:
        cfg = OrchestrationConfig(
            profile=profile,
            fs_hz=fs_hz,
            hpf_fc_hz=70.0,
            target_lufs=-19.0,
            tp_ceiling_dbtp=-3.0,
            output_bits=24,
        )
    elif profile == OrchestrationProfile.POST_GEN_TTS:
        cfg = OrchestrationConfig(
            profile=profile,
            fs_hz=fs_hz,
            hpf_fc_hz=75.0,
            sub_fc_hz=350.0,
            sub_gain_db=-1.5,
            deess_max_gr_db=-2.5,
            tilt_slope_db_oct=-0.4,
            dyn_3k5_gain_db=-1.5,
            shaper_mode=ShaperMode.POLY_H2_H3,
            poly_a2=0.05,
            poly_a3=0.03,
            warm_wet_mix=0.25,
            fet_enable=False,
            opto_ratio=2.0,
            opto_knee_db=8.0,
            air_enable=True,
            air_fc_hz=8500.0,
            air_gain_db=0.8,
            ir_wet=0.0,
            target_lufs=-16.0,
            tp_ceiling_dbtp=-1.5,
        )
    elif profile == OrchestrationProfile.SPOKEN_WORD:
        cfg = OrchestrationConfig(
            profile=profile,
            fs_hz=fs_hz,
            hpf_fc_hz=80.0,
            sub_fc_hz=320.0,
            sub_gain_db=-2.0,
            deess_max_gr_db=-3.0,
            tilt_slope_db_oct=-0.6,
            dyn_3k5_gain_db=-2.0,
            shaper_mode=ShaperMode.ASYM_TANH,
            sat_g=1.4,
            sat_b=0.20,
            warm_wet_mix=0.30,
            fet_enable=True,
            par_blend=0.0,
            air_enable=False,
            ir_wet=0.02,
            target_lufs=-16.0,
            tp_ceiling_dbtp=-3.0,
        )
    elif profile == OrchestrationProfile.BROADCAST_VO:
        cfg = OrchestrationConfig(
            profile=profile,
            fs_hz=fs_hz,
            hpf_fc_hz=80.0,
            sub_fc_hz=300.0,
            sub_gain_db=-2.5,
            deess_max_gr_db=-4.0,
            tilt_slope_db_oct=-0.5,
            dyn_3k5_gain_db=-2.0,
            shaper_mode=ShaperMode.BYPASS,
            fet_enable=True,
            par_blend=0.10,
            air_enable=True,
            air_fc_hz=10500.0 if fs_hz == 24000 else 12000.0,
            air_gain_db=1.0,
            ir_wet=0.0,
            target_lufs=-23.0,
            tp_ceiling_dbtp=-2.0,
        )
    else:  # MUSIC_LEAD
        cfg = OrchestrationConfig(
            profile=profile,
            fs_hz=fs_hz,
            hpf_fc_hz=85.0,
            sub_fc_hz=300.0,
            sub_gain_db=-3.0,
            deess_max_gr_db=-3.5,
            tilt_slope_db_oct=-0.7,
            dyn_3k5_gain_db=-2.5,
            shaper_mode=ShaperMode.ASYM_TANH,
            xo_lo_hz=120.0,
            xo_hi_hz=4500.0,
            sat_g=1.6,
            sat_b=0.25,
            warm_wet_mix=1.0,
            fet_enable=True,
            par_blend=0.15,
            air_enable=True,
            air_fc_hz=12000.0,
            air_gain_db=1.5,
            ir_wet=0.06,
            target_lufs=-14.0,
            tp_ceiling_dbtp=-1.0,
        )
    validate_orchestration(cfg)
    return cfg


def _rbj_peaking(x: np.ndarray, fs: int, fc: float, q: float, gain_db: float) -> np.ndarray:
    """Apply a minimum-phase RBJ peaking biquad filter."""
    if gain_db == 0.0:
        return x.copy()
    w0 = 2.0 * math.pi * fc / fs
    alpha, a_lin, cw = math.sin(w0) / (2.0 * q), 10.0 ** (gain_db / 40.0), math.cos(w0)
    b = np.array([1.0 + alpha * a_lin, -2.0 * cw, 1.0 - alpha * a_lin])
    a = np.array([1.0 + alpha / a_lin, -2.0 * cw, 1.0 - alpha / a_lin])
    return lfilter(b / a[0], a / a[0], x)


def _rbj_high_shelf(x: np.ndarray, fs: int, fc: float, gain_db: float) -> np.ndarray:
    """Apply a monotonic RBJ high-shelf biquad filter (S = 1.0)."""
    if gain_db == 0.0:
        return x.copy()
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    a_lin = 10.0 ** (gain_db / 40.0)
    sq_a = 2.0 * math.sqrt(a_lin) * (math.sin(w0) / 2.0 * math.sqrt(2.0))
    b = np.array(
        [
            a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw + sq_a),
            -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cw),
            a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw - sq_a),
        ]
    )
    a = np.array(
        [
            (a_lin + 1.0) - (a_lin - 1.0) * cw + sq_a,
            2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cw),
            (a_lin + 1.0) - (a_lin - 1.0) * cw - sq_a,
        ]
    )
    return lfilter(b / a[0], a / a[0], x)


def _butterworth_allpass_2nd(x: np.ndarray, fs: int, fc: float) -> np.ndarray:
    """2nd-order Butterworth allpass matching the 360-degree phase shift of an LR4 split."""
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([1.0 - alpha, -2.0 * cw, 1.0 + alpha], dtype=np.float64) / a0
    a = np.array([a0, -2.0 * cw, 1.0 - alpha], dtype=np.float64) / a0
    return lfilter(b, a, x)


def _lr4_split(x: np.ndarray, fs: int, fc: float) -> Tuple[np.ndarray, np.ndarray]:
    """Split signal into in-phase low/high bands via cascaded 2nd-order Butterworth (LR4)."""
    sos_lp = butter(2, fc / (0.5 * fs), btype="low", output="sos")
    sos_hp = butter(2, fc / (0.5 * fs), btype="high", output="sos")
    return sosfilt(sos_lp, sosfilt(sos_lp, x)), sosfilt(sos_hp, sosfilt(sos_hp, x))


def _soft_knee_comp(
    x: np.ndarray,
    fs: int,
    thresh_db: float,
    ratio: float,
    knee_db: float,
    atk_ms: float,
    rel_ms: float,
    rms_mode: bool,
) -> np.ndarray:
    """Apply a decoupled-ballistics soft-knee compressor (peak FET or RMS Opto)."""
    a_atk = math.exp(-1.0 / (fs * atk_ms * 1e-3))
    a_rel = math.exp(-1.0 / (fs * rel_ms * 1e-3))
    env, half_w, gain = 0.0, 0.5 * knee_db, np.ones_like(x)
    for n, s in enumerate(x):
        det = s * s if rms_mode else abs(s)
        c = a_atk if det > env else a_rel
        env = c * env + (1.0 - c) * det
        lvl = (10.0 if rms_mode else 20.0) * math.log10(max(env, EPS_FLOOR))
        over = lvl - thresh_db
        if over <= -half_w:
            gr = 0.0
        elif knee_db > 0.0 and over < half_w:
            gr = -((1.0 - 1.0 / ratio) * (over + half_w) ** 2) / (2.0 * knee_db)
        else:
            gr = -(1.0 - 1.0 / ratio) * over
        gain[n] = 10.0 ** (gr / 20.0)
    return x * gain


def integrated_lufs(x: np.ndarray, fs: int) -> float:
    """Compute ITU-R BS.1770-4 gated integrated loudness in LUFS."""
    b1, a1, b2, a2 = K_WEIGHT_TABLE[fs]
    y = lfilter(b2, a2, lfilter(b1, a1, x))
    blk, hop = int(round(0.4 * fs)), int(round(0.1 * fs))
    if len(y) < blk:
        z_s = float(np.mean(y ** 2))
        return -math.inf if z_s <= EPS_FLOOR else -0.691 + 10.0 * math.log10(z_s)
    z = np.array([np.mean(y[i : i + blk] ** 2) for i in range(0, len(y) - blk + 1, hop)])
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, EPS_FLOOR))
    z_abs = z[l_blk > BS1770_ABS_GATE_LKFS]
    if z_abs.size == 0:
        return -math.inf
    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(z_abs))) + BS1770_REL_GATE_LU
    z_rel = z[l_blk > max(BS1770_ABS_GATE_LKFS, gamma_r)]
    return -math.inf if z_rel.size == 0 else float(-0.691 + 10.0 * math.log10(float(np.mean(z_rel))))


def true_peak_dbtp(x: np.ndarray) -> float:
    """Estimate continuous-time true peak in dBTP via 4x polyphase oversampling."""
    return 20.0 * math.log10(max(float(np.max(np.abs(resample_poly(x, LIM_OS_FACTOR, 1)))), EPS_FLOOR))


def execute_orchestration(
    x: np.ndarray,
    cfg: OrchestrationConfig,
    rng_seed: int = 0,
    preserve_input_sr: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run Slots S0-S9 deterministically; return (processed_audio, telemetry_dict).

    Applies causal tail padding equal to (S3 + S9) lookahead and strips the
    exact lookahead shift at exit so output aligns 1:1 with input timing.
    """
    validate_orchestration(cfg)
    sig = np.asarray(x, dtype=np.float64)
    if sig.ndim != 1 or sig.size == 0 or not np.all(np.isfinite(sig)):
        raise ValueError("Input audio must be a non-empty, finite 1-D mono array.")

    # S0: 24 kHz -> 48 kHz bridge when S5 warming is active
    warming_active = cfg.shaper_mode != ShaperMode.BYPASS
    eff_fs = cfg.fs_hz
    bridged = False
    if cfg.fs_hz < FS_WARMING_MIN_HZ and warming_active:
        sig, eff_fs = resample_poly(sig, 2, 1), FS_WARMING_BRIDGE_HZ
        bridged = True

    orig_eff_len = len(sig)
    la_de = max(1, int(round(eff_fs * cfg.deess_la_ms * 1e-3))) if cfg.deess_max_gr_db < 0.0 else 0
    if la_de > 0:
        sig = np.concatenate([sig, np.zeros(la_de, dtype=np.float64)])

    # S1: Entry DC blocker + 2nd-order Butterworth HPF
    sig = lfilter([1.0, -1.0], [1.0, -cfg.dc_pole_r], sig)
    w0 = 2.0 * math.pi * cfg.hpf_fc_hz / eff_fs
    cw, al = math.cos(w0), math.sin(w0) / (2.0 * HPF_Q_BUTTERWORTH)
    sig = lfilter(
        [
            (1.0 + cw) / (2.0 * (1.0 + al)),
            -(1.0 + cw) / (1.0 + al),
            (1.0 + cw) / (2.0 * (1.0 + al)),
        ],
        [1.0, -2.0 * cw / (1.0 + al), (1.0 - al) / (1.0 + al)],
        sig,
    )

    # S2: Subtractive mud bell
    sig = _rbj_peaking(sig, eff_fs, cfg.sub_fc_hz, cfg.sub_q, cfg.sub_gain_db)

    # S3: 4.5-9.0 kHz lookahead de-esser
    if cfg.deess_max_gr_db < 0.0:
        fc_de = math.sqrt(DEESS_F_LO_HZ * DEESS_F_HI_HZ)
        q_de = fc_de / (DEESS_F_HI_HZ - DEESS_F_LO_HZ)
        w0_de = 2.0 * math.pi * fc_de / eff_fs
        al_de, cw_de = math.sin(w0_de) / (2.0 * q_de), math.cos(w0_de)
        x_sc = lfilter(
            [al_de / (1.0 + al_de), 0.0, -al_de / (1.0 + al_de)],
            [1.0, -2.0 * cw_de / (1.0 + al_de), (1.0 - al_de) / (1.0 + al_de)],
            sig,
        )
        a_a, a_r = math.exp(-1.0 / (eff_fs * 0.001)), math.exp(-1.0 / (eff_fs * 0.025))
        env, g_de = 0.0, np.ones_like(sig)
        for n, s in enumerate(x_sc):
            m = abs(s)
            c = a_a if m > env else a_r
            env = c * env + (1.0 - c) * m
            lvl = 20.0 * math.log10(max(env, EPS_FLOOR))
            gr = max(
                cfg.deess_max_gr_db,
                min(0.0, (cfg.deess_thresh_db - lvl) * (1.0 - 1.0 / cfg.deess_ratio)),
            )
            g_de[n] = 10.0 ** (gr / 20.0)
        sig = np.concatenate([np.zeros(la_de), sig[:-la_de]]) * g_de
        # Align S3 lookahead immediately so S4-S7 never process padded zeros.
        sig = sig[la_de : la_de + orig_eff_len]

    # S4: Spectral tilt + dynamic upper-mid bell
    if cfg.tilt_slope_db_oct < 0.0:
        sig = _rbj_high_shelf(sig, eff_fs, cfg.tilt_pivot_hz, cfg.tilt_slope_db_oct * 2.0)
    if cfg.dyn_3k5_gain_db < 0.0:
        sig = _rbj_peaking(sig, eff_fs, cfg.dyn_3k5_fc_hz, 1.4, cfg.dyn_3k5_gain_db)

    # S5: LR4 3-band warming core + post-shaper DC blocker
    if warming_active:
        lo_b, rest_b = _lr4_split(sig, eff_fs, cfg.xo_lo_hz)
        core_b, hi_b = _lr4_split(rest_b, eff_fs, cfg.xo_hi_hz)
        # Match the 360-degree phase rotation of the upper LR4 split on the low band.
        lo_b = _butterworth_allpass_2nd(lo_b, eff_fs, cfg.xo_hi_hz)
        core_os = resample_poly(core_b, cfg.sat_os_factor, 1)
        if cfg.shaper_mode == ShaperMode.POLY_H2_H3:
            lim = min(1.2, 1.0 / math.sqrt(3.0 * cfg.poly_a3))
            xc = np.clip(core_os, -lim, lim)
            sh_os = xc + cfg.poly_a2 * (xc ** 2) - cfg.poly_a3 * (xc ** 3)
        else:
            tb = math.tanh(cfg.sat_b)
            sh_os = (np.tanh(cfg.sat_g * core_os + cfg.sat_b) - tb) / (cfg.sat_g * (1.0 - tb * tb))
        sh = resample_poly(sh_os, 1, cfg.sat_os_factor)[: len(core_b)]
        sh = lfilter([1.0, -1.0], [1.0, -math.exp(-2.0 * math.pi * cfg.f_dc_post_hz / eff_fs)], sh)
        sig = lo_b + (1.0 - cfg.warm_wet_mix) * core_b + cfg.warm_wet_mix * sh + hi_b

    # S6: Unified serial/parallel dynamics
    if cfg.fet_enable:
        sig = _soft_knee_comp(
            sig,
            eff_fs,
            cfg.fet_thresh_db,
            cfg.fet_ratio,
            cfg.fet_knee_db,
            cfg.fet_atk_ms,
            cfg.fet_rel_ms,
            rms_mode=False,
        )
    sig_opto = _soft_knee_comp(
        sig,
        eff_fs,
        cfg.opto_thresh_db,
        cfg.opto_ratio,
        cfg.opto_knee_db,
        cfg.opto_atk_ms,
        cfg.opto_rel_ms,
        rms_mode=True,
    )
    if cfg.par_blend > 0.0:
        sig_ny = _soft_knee_comp(
            sig_opto,
            eff_fs,
            cfg.fet_thresh_db - 6.0,
            FET_RATIO_MAX,
            2.0,
            FET_ATK_MIN_MS,
            FET_REL_MIN_MS,
            rms_mode=False,
        )
        sig = (1.0 - cfg.par_blend) * sig_opto + cfg.par_blend * sig_ny
    else:
        sig = sig_opto

    # S7: Air shelf + micro-ambience IR
    if cfg.air_enable and cfg.air_gain_db > 0.0:
        sig = _rbj_high_shelf(sig, eff_fs, cfg.air_fc_hz, cfg.air_gain_db)
    if cfg.ir_wet > 0.0:
        ir_len = int(round(0.018 * eff_fs))
        t_ir = np.arange(ir_len, dtype=np.float64) / eff_fs
        ir = np.random.default_rng(rng_seed + 17).standard_normal(ir_len) * np.exp(-t_ir / 0.004)
        ir[0] = 0.0
        ir /= max(float(np.linalg.norm(ir)), EPS_FLOOR)
        sig = (1.0 - cfg.ir_wet) * sig + cfg.ir_wet * np.convolve(sig, ir, mode="full")[: len(sig)]

    # Decimate 48 -> 24 kHz BEFORE S8/S9 so limiting & dither see final rate
    if bridged and preserve_input_sr:
        sig = resample_poly(sig, 1, 2)[: len(x)]
        eff_fs = cfg.fs_hz

    # S8: BS.1770-4 loudness metering & calibration trim at final sample rate.
    # Cap positive makeup gain at +6.0 dB on TTS/reference profiles so hushed/breathy
    # takes never drag up the noise floor; mastering profiles retain full +18.0 dB headroom.
    max_makeup_db = (
        6.0
        if cfg.profile in (OrchestrationProfile.PRE_EXTRACT, OrchestrationProfile.POST_GEN_TTS)
        else 18.0
    )
    lufs_pre = integrated_lufs(sig, eff_fs)
    trim_db = (
        0.0
        if not math.isfinite(lufs_pre)
        else max(-18.0, min(max_makeup_db, cfg.target_lufs - lufs_pre))
    )
    sig = sig * (10.0 ** (trim_db / 20.0))

    # S9: 4x lookahead true-peak limiter + TPDF quantization at final sample rate
    la_lim = max(1, int(round(eff_fs * cfg.lim_la_ms * 1e-3)))
    sig_len = len(sig)
    sig_pad = np.concatenate([sig, np.zeros(la_lim, dtype=np.float64)])
    ceil_lin = 10.0 ** (cfg.tp_ceiling_dbtp / 20.0)
    x_os = resample_poly(sig_pad, LIM_OS_FACTOR, 1)
    pad = (-len(x_os)) % LIM_OS_FACTOR
    if pad:
        x_os = np.pad(x_os, (0, pad))
    peak_base = np.max(np.abs(x_os).reshape(-1, LIM_OS_FACTOR), axis=1)[: len(sig_pad)]
    req_g = np.minimum(1.0, ceil_lin / np.maximum(peak_base, EPS_FLOOR))
    # O(N) sliding-window minimum via scipy.ndimage.minimum_filter1d (causal window of la_lim + 1)
    win = la_lim + 1
    w_min_arr = minimum_filter1d(req_g, size=win, origin=(win // 2) - (1 - win % 2), mode="nearest")
    a_rl = math.exp(-1.0 / (eff_fs * cfg.lim_rel_ms * 1e-3))
    g_env, g_cur = np.ones_like(sig_pad), 1.0
    for n in range(len(sig_pad)):
        wm = float(w_min_arr[n])
        g_cur = wm if wm < g_cur else a_rl * g_cur + (1.0 - a_rl) * wm
        g_env[n] = g_cur
    g_sm = np.convolve(g_env, np.ones(la_lim) / la_lim, mode="same")
    out_full = np.concatenate([np.zeros(la_lim), sig_pad[:-la_lim]]) * np.minimum(g_env, g_sm)
    out = out_full[la_lim : la_lim + sig_len]

    tp_post = true_peak_dbtp(out)
    if tp_post > cfg.tp_ceiling_dbtp:
        out = out * (10.0 ** ((cfg.tp_ceiling_dbtp - tp_post) / 20.0))
    if cfg.output_bits in (16, 24):
        lsb = 1.0 / float(1 << (cfg.output_bits - 1))
        rng = np.random.default_rng(rng_seed)
        dither = (rng.uniform(-0.5, 0.5, len(out)) - rng.uniform(-0.5, 0.5, len(out))) * lsb
        out = np.clip(np.round((out + dither) / lsb) * lsb, -1.0, 1.0 - lsb)

    return out, {
        "effective_fs_hz": float(eff_fs),
        "lufs_pre_trim": lufs_pre,
        "trim_applied_db": trim_db,
        "lufs_post": integrated_lufs(out, eff_fs),
        "true_peak_dbtp": true_peak_dbtp(out),
    }


def _apply_pace_if_needed(x: np.ndarray, fs: int, pace: float) -> np.ndarray:
    if abs(pace - 1.0) <= 1e-4:
        return x
    from audiostretchy import stretch_audio

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.wav")
        dst = os.path.join(td, "out.wav")
        sf.write(src, x, fs, subtype="FLOAT")
        stretch_audio(src, dst, ratio=1.0 / pace)
        y, _ = sf.read(dst, dtype="float64")
        return np.asarray(y, dtype=np.float64).reshape(-1)


def _sync_manifest(in_dir: str, out_dir: str) -> None:
    src_manifest = os.path.join(in_dir, "manifest.jsonl")
    if not os.path.isfile(src_manifest):
        return
    dst_manifest = os.path.join(out_dir, "manifest.jsonl")
    out_lines: List[str] = []
    with open(src_manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("wav_path", "wav", "path"):
                if key in row:
                    fname = os.path.basename(str(row[key]).replace("\\", "/"))
                    row[key] = os.path.join(out_dir, fname)
                    break
            out_lines.append(json.dumps(row, ensure_ascii=False))
    with open(dst_manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")


def run_self_test() -> None:
    """Verify all 5 profiles across 24/44.1/48 kHz plus validation invariants."""
    print("=== SPEC-DSP-ORCH-001 Self-Test ===")
    for fs in FS_SUPPORTED_HZ:
        t = np.arange(int(1.2 * fs), dtype=np.float64) / fs
        sig = (
            0.22 * np.sin(2.0 * math.pi * 220.0 * t)
            + 0.14 * np.sin(2.0 * math.pi * 880.0 * t)
            + 0.06 * np.sin(2.0 * math.pi * 6200.0 * t)
        )
        for prof in OrchestrationProfile:
            cfg = route_profile(prof, fs)
            out, m = execute_orchestration(sig, cfg, rng_seed=42)
            assert np.all(np.isfinite(out)), f"Non-finite output for {prof.value} @ {fs}"
            assert m["true_peak_dbtp"] <= cfg.tp_ceiling_dbtp + 0.05, (
                f"TP violation {m['true_peak_dbtp']:.2f} > {cfg.tp_ceiling_dbtp}"
            )
            assert abs(m["lufs_post"] - cfg.target_lufs) <= 1.5, (
                f"LUFS drift {m['lufs_post']:.2f} vs {cfg.target_lufs}"
            )
            print(
                f"  {prof.value:<13} @ {fs:5d}Hz -> {int(m['effective_fs_hz']):5d}Hz | "
                f"LUFS={m['lufs_post']:6.2f} (tgt {cfg.target_lufs:5.1f}) | "
                f"TP={m['true_peak_dbtp']:6.2f} dBTP"
            )

    # Guard checks
    try:
        bad_pre = replace(route_profile(OrchestrationProfile.PRE_EXTRACT, 24000), sub_gain_db=-1.0)
        validate_orchestration(bad_pre)
        raise AssertionError("PRE_EXTRACT guard failed to reject sub_gain_db=-1.0")
    except ValueError:
        pass

    try:
        bad_nyq = replace(route_profile(OrchestrationProfile.BROADCAST_VO, 24000), air_fc_hz=12000.0)
        validate_orchestration(bad_nyq)
        raise AssertionError("Nyquist guard failed to reject 12000 Hz air shelf at 24 kHz")
    except ValueError:
        pass

    # LR4 4 kHz allpass phase-compensation flatness check (dry wet_mix=0.0)
    fs_lr = 48000
    t_lr = np.arange(fs_lr, dtype=np.float64) / fs_lr
    for freq in (80.0, 500.0, 2500.0, 6000.0):
        tone = 0.2 * np.sin(2.0 * math.pi * freq * t_lr)
        lo_b, rest_b = _lr4_split(tone, fs_lr, 150.0)
        core_b, hi_b = _lr4_split(rest_b, fs_lr, 4000.0)
        lo_b = _butterworth_allpass_2nd(lo_b, fs_lr, 4000.0)
        rebuilt = lo_b + core_b + hi_b
        rms_in = float(np.sqrt(np.mean(tone[fs_lr // 2 :] ** 2)))
        rms_out = float(np.sqrt(np.mean(rebuilt[fs_lr // 2 :] ** 2)))
        ratio = rms_out / rms_in
        assert abs(ratio - 1.0) < 0.03, f"LR4 dry magnitude drift at {freq} Hz: ratio={ratio:.4f}"

    print("PASS: All 5 SPEC-DSP-ORCH-001 profiles, 3 sample rates, and guards verified.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPEC-DSP-ORCH-001 (Rev 1.0.0) Unified 10-Slot Vocal & TTS Pipeline"
    )
    parser.add_argument("-i", "--input", help="Input WAV file or directory")
    parser.add_argument("-o", "--output", help="Output WAV file or directory")
    parser.add_argument(
        "--profile",
        choices=[p.value for p in OrchestrationProfile],
        default="post_gen_tts",
        help="Orchestration profile (default: post_gen_tts)",
    )
    parser.add_argument(
        "--pace",
        type=float,
        default=1.0,
        help="Optional pitch-preserving pace multiplier before S0 (e.g., 1.20 for PRE_EXTRACT)",
    )
    parser.add_argument(
        "--preserve-sr",
        action="store_true",
        help="Decimate 48 kHz bridged output back to input 24 kHz after Slot S9",
    )
    parser.add_argument("--bits", type=int, choices=[16, 24, 32], default=24)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.input or not args.output:
        parser.error("Provide -i/--input and -o/--output (or --self-test).")

    prof = OrchestrationProfile(args.profile)
    subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}[args.bits]

    def process_one(src_path: str, dst_path: str) -> str:
        if args.skip_existing and os.path.isfile(dst_path):
            return f"SKIP {os.path.basename(src_path)}"
        data, sr = sf.read(src_path, dtype="float64")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = _apply_pace_if_needed(data, sr, args.pace)
        cfg = replace(route_profile(prof, sr), output_bits=args.bits)
        seed = int.from_bytes(hashlib.blake2b(src_path.encode("utf-8"), digest_size=4).digest(), "little")
        out, m = execute_orchestration(
            data, cfg, rng_seed=seed, preserve_input_sr=args.preserve_sr
        )
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        sf.write(dst_path, out, int(m["effective_fs_hz"]), subtype=subtype)
        return (
            f"OK {os.path.basename(src_path)} ({sr}->{int(m['effective_fs_hz'])}Hz) | "
            f"LUFS={m['lufs_post']:.2f} | TP={m['true_peak_dbtp']:.2f} dBTP"
        )

    t0 = time.perf_counter()
    if os.path.isfile(args.input):
        print(process_one(args.input, args.output))
    else:
        os.makedirs(args.output, exist_ok=True)
        wavs = sorted(glob.glob(os.path.join(args.input, "*.wav")))
        pairs = [(w, os.path.join(args.output, os.path.basename(w))) for w in wavs]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for msg in ex.map(lambda p: process_one(*p), pairs):
                print(msg)
        _sync_manifest(args.input, args.output)
        print(f"Done: {len(pairs)} WAV(s) in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
