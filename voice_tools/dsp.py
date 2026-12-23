#!/usr/bin/env python3
"""Unified 10-slot vocal and TTS DSP orchestrator for SPEC-DSP-ORCH-001 (Rev 1.0.0).

Unifies SPEC-DSP-VOCAL-001 (Rev 0.1.0) and SPEC-DSP-VOCAL-002 (Rev 1.1.0) into a
single deduplicated 10-slot (S0-S9) mono vocal and TTS orchestration pipeline across
5 canonical profiles:
  - pre_extract  : Strictly linear TTS encoder conditioning (0.0% THD, -19 LUFS, -3 dBTP)
  - post_gen_tts : Post-synthesis TTS warming + mastering (Poly H2/H3, -16 LUFS, -1.5 dBTP)
  - spoken_word  : Podcast / dialogue vocal mastering (Asym tanh, FET->Opto, 2% IR, -16 LUFS, -3 dBTP)
  - broadcast_vo : EBU R128 broadcast voiceover (FET->Opto + 10% NY, +1 dB air, -23 LUFS, -2 dBTP)
  - music_lead   : Dense vocal presence (Asym tanh 100%, FET->Opto + 15% NY, 6% IR, -14 LUFS, -1 dBTP)
"""

__all__ = [
    "AB_LOUDNESS_TOL_DB",
    "AIR_FC_MAX_HZ",
    "AIR_FC_MIN_HZ",
    "AIR_GAIN_MAX_DB",
    "AIR_GAIN_MIN_DB",
    "BS1770_ABS_GATE_LKFS",
    "BS1770_REL_GATE_LU",
    "DC_POLE_R_MAX",
    "DC_POLE_R_MIN",
    "DC_POLE_R_NOM",
    "DEESS_F_HI_HZ",
    "DEESS_F_LO_HZ",
    "DEESS_LA_MAX_MS",
    "DEESS_LA_MIN_MS",
    "DEESS_MAX_GR_DB",
    "DYN_3K5_FC_MAX_HZ",
    "DYN_3K5_FC_MIN_HZ",
    "DYN_3K5_GAIN_MAX_DB",
    "DYN_3K5_GAIN_MIN_DB",
    "EPS_FLOOR",
    "FET_ATK_MAX_MS",
    "FET_ATK_MIN_MS",
    "FET_RATIO_MAX",
    "FET_RATIO_MIN",
    "FET_REL_MAX_MS",
    "FET_REL_MIN_MS",
    "FS_SUPPORTED_HZ",
    "FS_WARMING_BRIDGE_HZ",
    "FS_WARMING_MIN_HZ",
    "F_DC_POST_MAX_HZ",
    "F_DC_POST_MIN_HZ",
    "F_DC_POST_NOM_HZ",
    "HPF_FC_MAX_HZ",
    "HPF_FC_MIN_HZ",
    "HPF_FC_NOM_HZ",
    "HPF_Q_BUTTERWORTH",
    "IR_WET_MAX",
    "IR_WET_MIN",
    "K_WEIGHT_TABLE",
    "LIM_LA_MAX_MS",
    "LIM_LA_MIN_MS",
    "LIM_OS_FACTOR",
    "LIM_REL_MAX_MS",
    "LIM_REL_MIN_MS",
    "NYQUIST_GUARD_RATIO",
    "OPTO_ATK_MAX_MS",
    "OPTO_ATK_MIN_MS",
    "OPTO_RATIO_MAX",
    "OPTO_RATIO_MIN",
    "OPTO_REL_MAX_MS",
    "OPTO_REL_MIN_MS",
    "PAR_BLEND_MAX",
    "PAR_BLEND_MIN",
    "POLY_A2_MAX",
    "POLY_A2_MIN",
    "POLY_A3_MAX",
    "POLY_A3_MIN",
    "SAT_B_MAX",
    "SAT_B_MIN",
    "SAT_G_MAX",
    "SAT_G_MIN",
    "SAT_OS_VALID",
    "SUB_GAIN_MAX_DB",
    "SUB_GAIN_MIN_DB",
    "SUB_Q_MAX",
    "SUB_Q_MIN",
    "TILT_PIVOT_MAX_HZ",
    "TILT_PIVOT_MIN_HZ",
    "TILT_SLOPE_MAX_DB_OCT",
    "TILT_SLOPE_MIN_DB_OCT",
    "TP_CEILING_MAX_DBTP",
    "TP_CEILING_MIN_DBTP",
    "WARM_WET_MAX",
    "WARM_WET_MIN",
    "XO_HI_MAX_HZ",
    "XO_HI_MIN_HZ",
    "XO_HI_NOM_HZ",
    "XO_LO_MAX_HZ",
    "XO_LO_MIN_HZ",
    "XO_LO_NOM_HZ",
    "CompressorParams",
    "OrchestrationConfig",
    "OrchestrationProfile",
    "ShaperMode",
    "apply_pace_if_needed",
    "execute_orchestration",
    "integrated_lufs",
    "main",
    "route_profile",
    "run_self_test",
    "true_peak_dbtp",
    "validate_orchestration",
]

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import TypeAdapter, ValidationError
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt

# Section 6 Consolidated Master Parameter Bounds
FS_SUPPORTED_HZ: tuple[int, ...] = (24000, 44100, 48000)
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
SAT_OS_VALID: tuple[int, ...] = (2, 4, 8)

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

_VALID_OUTPUT_BITS: tuple[int, ...] = (16, 24, 32)
_DITHER_OUTPUT_BITS: tuple[int, ...] = (16, 24)
_SUBTYPE_BY_BITS: dict[int, str] = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
_PACE_UNITY_TOL = 1e-4
_FS_24K = 24000
_SELF_TEST_TP_TOL_DB = 0.05
_SELF_TEST_LUFS_TOL_DB = 1.5
_SELF_TEST_LR4_TOL = 0.03

# ITU-R BS.1770-4 bilinear K-weighting tables (SPEC-DSP-VOCAL-002 Section 4)
K_WEIGHT_TABLE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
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


@dataclass(frozen=True, slots=True)
class CompressorParams:
    """Ballistics and transfer parameters for a soft-knee compressor stage."""

    thresh_db: float
    ratio: float
    knee_db: float
    atk_ms: float
    rel_ms: float


@dataclass(frozen=True, slots=True)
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


def _check_range(
    name: str,
    value: float,
    bounds: tuple[float, float],
    *,
    strict_lo: bool = False,
) -> None:
    """Validate that `value` lies within `[lo, hi]` (or `(lo, hi]` if `strict_lo`)."""
    lo, hi = bounds
    valid = (lo < value <= hi) if strict_lo else (lo <= value <= hi)
    if not valid:
        bracket = "(" if strict_lo else "["
        msg = f"{name}={value} outside {bracket}{lo}, {hi}]."
        raise ValueError(msg)


def _validate_eq_and_deess(cfg: OrchestrationConfig, nyq_guard_hz: float) -> None:
    """Validate Slots S1-S4 bounds and Nyquist guards."""
    checks: tuple[tuple[str, float, tuple[float, float], bool], ...] = (
        ("dc_pole_r", cfg.dc_pole_r, (DC_POLE_R_MIN, DC_POLE_R_MAX), False),
        ("hpf_fc_hz", cfg.hpf_fc_hz, (HPF_FC_MIN_HZ, HPF_FC_MAX_HZ), False),
        ("sub_fc_hz", cfg.sub_fc_hz, (0.0, nyq_guard_hz), True),
        ("sub_q", cfg.sub_q, (SUB_Q_MIN, SUB_Q_MAX), False),
        ("sub_gain_db", cfg.sub_gain_db, (SUB_GAIN_MIN_DB, SUB_GAIN_MAX_DB), False),
        ("deess_max_gr_db", cfg.deess_max_gr_db, (DEESS_MAX_GR_DB, 0.0), False),
        ("deess_la_ms", cfg.deess_la_ms, (DEESS_LA_MIN_MS, DEESS_LA_MAX_MS), False),
        (
            "tilt_slope_db_oct",
            cfg.tilt_slope_db_oct,
            (TILT_SLOPE_MIN_DB_OCT, TILT_SLOPE_MAX_DB_OCT),
            False,
        ),
        (
            "tilt_pivot_hz",
            cfg.tilt_pivot_hz,
            (TILT_PIVOT_MIN_HZ, TILT_PIVOT_MAX_HZ),
            False,
        ),
        (
            "dyn_3k5_fc_hz",
            cfg.dyn_3k5_fc_hz,
            (DYN_3K5_FC_MIN_HZ, DYN_3K5_FC_MAX_HZ),
            False,
        ),
        (
            "dyn_3k5_gain_db",
            cfg.dyn_3k5_gain_db,
            (DYN_3K5_GAIN_MIN_DB, DYN_3K5_GAIN_MAX_DB),
            False,
        ),
    )
    for name, val, bounds, strict_lo in checks:
        _check_range(name, val, bounds, strict_lo=strict_lo)


def _validate_warming(cfg: OrchestrationConfig) -> None:
    """Validate Slot S5 warming parameters when saturation is active."""
    if cfg.shaper_mode == ShaperMode.BYPASS:
        return
    _check_range("xo_lo_hz", cfg.xo_lo_hz, (XO_LO_MIN_HZ, XO_LO_MAX_HZ))
    _check_range("xo_hi_hz", cfg.xo_hi_hz, (XO_HI_MIN_HZ, XO_HI_MAX_HZ))
    if cfg.sat_os_factor not in SAT_OS_VALID:
        msg = f"sat_os_factor={cfg.sat_os_factor} not in {SAT_OS_VALID}."
        raise ValueError(msg)
    _check_range("f_dc_post_hz", cfg.f_dc_post_hz, (F_DC_POST_MIN_HZ, F_DC_POST_MAX_HZ))
    _check_range(
        "warm_wet_mix",
        cfg.warm_wet_mix,
        (WARM_WET_MIN, WARM_WET_MAX),
        strict_lo=True,
    )
    if cfg.shaper_mode == ShaperMode.ASYM_TANH:
        _check_range("sat_g", cfg.sat_g, (SAT_G_MIN, SAT_G_MAX))
        _check_range("sat_b", cfg.sat_b, (SAT_B_MIN, SAT_B_MAX))
    elif cfg.shaper_mode == ShaperMode.POLY_H2_H3:
        _check_range("poly_a2", cfg.poly_a2, (POLY_A2_MIN, POLY_A2_MAX))
        _check_range("poly_a3", cfg.poly_a3, (POLY_A3_MIN, POLY_A3_MAX))


def _validate_dynamics_and_output(
    cfg: OrchestrationConfig,
    nyq_guard_hz: float,
) -> None:
    """Validate Slots S6-S9 dynamics, air shelf, IR, limiter, and bit depth."""
    _check_range("opto_atk_ms", cfg.opto_atk_ms, (OPTO_ATK_MIN_MS, OPTO_ATK_MAX_MS))
    _check_range("opto_rel_ms", cfg.opto_rel_ms, (OPTO_REL_MIN_MS, OPTO_REL_MAX_MS))
    _check_range("opto_ratio", cfg.opto_ratio, (OPTO_RATIO_MIN, OPTO_RATIO_MAX))
    _check_range("par_blend", cfg.par_blend, (PAR_BLEND_MIN, PAR_BLEND_MAX))
    if cfg.fet_enable:
        _check_range("fet_atk_ms", cfg.fet_atk_ms, (FET_ATK_MIN_MS, FET_ATK_MAX_MS))
        _check_range("fet_rel_ms", cfg.fet_rel_ms, (FET_REL_MIN_MS, FET_REL_MAX_MS))
        _check_range("fet_ratio", cfg.fet_ratio, (FET_RATIO_MIN, FET_RATIO_MAX))
    if cfg.air_enable:
        max_air_hz = min(AIR_FC_MAX_HZ, nyq_guard_hz)
        _check_range("air_fc_hz", cfg.air_fc_hz, (AIR_FC_MIN_HZ, max_air_hz))
        _check_range("air_gain_db", cfg.air_gain_db, (AIR_GAIN_MIN_DB, AIR_GAIN_MAX_DB))
    _check_range("ir_wet", cfg.ir_wet, (IR_WET_MIN, IR_WET_MAX))
    _check_range(
        "tp_ceiling_dbtp",
        cfg.tp_ceiling_dbtp,
        (TP_CEILING_MIN_DBTP, TP_CEILING_MAX_DBTP),
    )
    _check_range("lim_la_ms", cfg.lim_la_ms, (LIM_LA_MIN_MS, LIM_LA_MAX_MS))
    _check_range("lim_rel_ms", cfg.lim_rel_ms, (LIM_REL_MIN_MS, LIM_REL_MAX_MS))
    if cfg.output_bits not in _VALID_OUTPUT_BITS:
        msg = "output_bits must be 16, 24, or 32."
        raise ValueError(msg)


def _validate_pre_extract_purity(cfg: OrchestrationConfig) -> None:
    """Enforce strictly linear conditioning when `PRE_EXTRACT` is selected."""
    if cfg.profile != OrchestrationProfile.PRE_EXTRACT:
        return
    forbidden = (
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
    if any(forbidden):
        msg = (
            "PRE_EXTRACT forbids EQ, de-esser, tilt, saturation, FET, "
            "NY blend, air shelf, and IR."
        )
        raise ValueError(msg)


def validate_orchestration(cfg: OrchestrationConfig) -> None:
    """Enforce Section 6 bounds, Nyquist guards, and PRE_EXTRACT linear purity.

    Args:
        cfg: Orchestration configuration to validate.

    Raises:
        ValueError: If any parameter violates Section 6 bounds or profile rules.
    """
    if cfg.fs_hz not in FS_SUPPORTED_HZ:
        msg = f"fs_hz={cfg.fs_hz} Hz unsupported; must be in {FS_SUPPORTED_HZ} Hz."
        raise ValueError(msg)
    warming_active = cfg.shaper_mode != ShaperMode.BYPASS
    eff_fs = (
        FS_WARMING_BRIDGE_HZ
        if (cfg.fs_hz < FS_WARMING_MIN_HZ and warming_active)
        else cfg.fs_hz
    )
    nyq_guard_hz = NYQUIST_GUARD_RATIO * eff_fs

    _validate_eq_and_deess(cfg, nyq_guard_hz)
    _validate_warming(cfg)
    _validate_dynamics_and_output(cfg, nyq_guard_hz)
    _validate_pre_extract_purity(cfg)


def route_profile(
    profile: OrchestrationProfile,
    fs_hz: int = FS_WARMING_BRIDGE_HZ,
) -> OrchestrationConfig:
    """Return a validated canonical `OrchestrationConfig` for `profile`.

    Args:
        profile: Canonical SPEC-DSP-ORCH-001 profile.
        fs_hz: Input audio sample rate in Hz.

    Returns:
        Validated immutable `OrchestrationConfig`.
    """
    presets: dict[OrchestrationProfile, OrchestrationConfig] = {
        OrchestrationProfile.PRE_EXTRACT: OrchestrationConfig(
            profile=profile,
            fs_hz=fs_hz,
            hpf_fc_hz=70.0,
            target_lufs=-19.0,
            tp_ceiling_dbtp=-3.0,
            output_bits=24,
        ),
        OrchestrationProfile.POST_GEN_TTS: OrchestrationConfig(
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
        ),
        OrchestrationProfile.SPOKEN_WORD: OrchestrationConfig(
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
        ),
        OrchestrationProfile.BROADCAST_VO: OrchestrationConfig(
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
            air_fc_hz=10500.0 if fs_hz == _FS_24K else 12000.0,
            air_gain_db=1.0,
            ir_wet=0.0,
            target_lufs=-23.0,
            tp_ceiling_dbtp=-2.0,
        ),
        OrchestrationProfile.MUSIC_LEAD: OrchestrationConfig(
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
        ),
    }
    cfg = presets[profile]
    validate_orchestration(cfg)
    return cfg


def _rbj_peaking(
    x: np.ndarray,
    fs: int,
    fc: float,
    *,
    q: float,
    gain_db: float,
) -> np.ndarray:
    """Apply a minimum-phase RBJ peaking biquad filter."""
    if gain_db == 0.0:
        return x.copy()
    w0 = 2.0 * math.pi * fc / fs
    alpha, a_lin, cw = math.sin(w0) / (2.0 * q), 10.0 ** (gain_db / 40.0), math.cos(w0)
    b = np.array([1.0 + alpha * a_lin, -2.0 * cw, 1.0 - alpha * a_lin])
    a = np.array([1.0 + alpha / a_lin, -2.0 * cw, 1.0 - alpha / a_lin])
    return np.asarray(lfilter(b / a[0], a / a[0], x), dtype=np.float64)


def _rbj_high_shelf(
    x: np.ndarray,
    fs: int,
    fc: float,
    *,
    gain_db: float,
) -> np.ndarray:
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
    return np.asarray(lfilter(b / a[0], a / a[0], x), dtype=np.float64)


def _butterworth_allpass_2nd(x: np.ndarray, fs: int, fc: float) -> np.ndarray:
    """Apply 2nd-order Butterworth allpass matching LR4 360-degree phase shift."""
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([1.0 - alpha, -2.0 * cw, 1.0 + alpha], dtype=np.float64) / a0
    a = np.array([a0, -2.0 * cw, 1.0 - alpha], dtype=np.float64) / a0
    return np.asarray(lfilter(b, a, x), dtype=np.float64)


def _lr4_split(x: np.ndarray, fs: int, fc: float) -> tuple[np.ndarray, np.ndarray]:
    """Split signal into in-phase low/high bands via cascaded 2nd-order Butterworth."""
    sos_lp = butter(2, fc / (0.5 * fs), btype="low", output="sos")
    sos_hp = butter(2, fc / (0.5 * fs), btype="high", output="sos")
    lo = np.asarray(sosfilt(sos_lp, sosfilt(sos_lp, x)), dtype=np.float64)
    hi = np.asarray(sosfilt(sos_hp, sosfilt(sos_hp, x)), dtype=np.float64)
    return lo, hi


def _soft_knee_comp(
    x: np.ndarray,
    fs: int,
    params: CompressorParams,
    *,
    rms_mode: bool,
) -> np.ndarray:
    """Apply a decoupled-ballistics soft-knee compressor (peak FET or RMS Opto)."""
    a_atk = math.exp(-1.0 / (fs * params.atk_ms * 1e-3))
    a_rel = math.exp(-1.0 / (fs * params.rel_ms * 1e-3))
    env, half_w, gain = 0.0, 0.5 * params.knee_db, np.ones_like(x)
    scale_db = 10.0 if rms_mode else 20.0
    slope = 1.0 - 1.0 / params.ratio
    for n, sample in enumerate(x):
        det = sample * sample if rms_mode else abs(sample)
        coeff = a_atk if det > env else a_rel
        env = coeff * env + (1.0 - coeff) * det
        lvl = scale_db * math.log10(max(env, EPS_FLOOR))
        over = lvl - params.thresh_db
        if over <= -half_w:
            gr = 0.0
        elif params.knee_db > 0.0 and over < half_w:
            gr = -(slope * (over + half_w) ** 2) / (2.0 * params.knee_db)
        else:
            gr = -slope * over
        gain[n] = 10.0 ** (gr / 20.0)
    return x * gain


def integrated_lufs(x: np.ndarray, fs: int) -> float:
    """Compute ITU-R BS.1770-4 gated integrated loudness in LUFS.

    Args:
        x: 1-D audio waveform array.
        fs: Sample rate in Hz (must be in `K_WEIGHT_TABLE`).

    Returns:
        Integrated loudness in LUFS, or `-math.inf` for silence.
    """
    b1, a1, b2, a2 = K_WEIGHT_TABLE[fs]
    y = np.asarray(lfilter(b2, a2, lfilter(b1, a1, x)), dtype=np.float64)
    blk, hop = round(0.4 * fs), round(0.1 * fs)
    if len(y) < blk:
        z_s = float(np.mean(y**2))
        return -math.inf if z_s <= EPS_FLOOR else -0.691 + 10.0 * math.log10(z_s)
    z = np.array(
        [np.mean(y[i : i + blk] ** 2) for i in range(0, len(y) - blk + 1, hop)]
    )
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, EPS_FLOOR))
    z_abs = z[l_blk > BS1770_ABS_GATE_LKFS]
    if z_abs.size == 0:
        return -math.inf
    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(z_abs))) + BS1770_REL_GATE_LU
    z_rel = z[l_blk > max(BS1770_ABS_GATE_LKFS, gamma_r)]
    if z_rel.size == 0:
        return -math.inf
    return float(-0.691 + 10.0 * math.log10(float(np.mean(z_rel))))


def true_peak_dbtp(x: np.ndarray) -> float:
    """Estimate continuous-time true peak in dBTP via 4x polyphase oversampling.

    Args:
        x: 1-D audio waveform array.

    Returns:
        Estimated true peak in dBTP.
    """
    peak = float(np.max(np.abs(resample_poly(x, LIM_OS_FACTOR, 1))))
    return 20.0 * math.log10(max(peak, EPS_FLOOR))


def _slot_dc_hpf_sub(
    sig: np.ndarray,
    eff_fs: int,
    cfg: OrchestrationConfig,
) -> np.ndarray:
    """Run Slot S1 (DC blocker + Butterworth HPF) and Slot S2 (subtractive bell)."""
    sig = np.asarray(lfilter([1.0, -1.0], [1.0, -cfg.dc_pole_r], sig), dtype=np.float64)
    w0 = 2.0 * math.pi * cfg.hpf_fc_hz / eff_fs
    cw, al = math.cos(w0), math.sin(w0) / (2.0 * HPF_Q_BUTTERWORTH)
    sig = np.asarray(
        lfilter(
            [
                (1.0 + cw) / (2.0 * (1.0 + al)),
                -(1.0 + cw) / (1.0 + al),
                (1.0 + cw) / (2.0 * (1.0 + al)),
            ],
            [1.0, -2.0 * cw / (1.0 + al), (1.0 - al) / (1.0 + al)],
            sig,
        ),
        dtype=np.float64,
    )
    return _rbj_peaking(
        sig, eff_fs, cfg.sub_fc_hz, q=cfg.sub_q, gain_db=cfg.sub_gain_db
    )


def _slot_deess(
    sig: np.ndarray,
    eff_fs: int,
    cfg: OrchestrationConfig,
    *,
    orig_eff_len: int,
    la_de: int,
) -> np.ndarray:
    """Run Slot S3 (4.5-9.0 kHz lookahead de-esser) and realign causal padding."""
    if cfg.deess_max_gr_db >= 0.0:
        return sig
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
    for n, sample in enumerate(x_sc):
        mag = abs(sample)
        coeff = a_a if mag > env else a_r
        env = coeff * env + (1.0 - coeff) * mag
        lvl = 20.0 * math.log10(max(env, EPS_FLOOR))
        gr = max(
            cfg.deess_max_gr_db,
            min(0.0, (cfg.deess_thresh_db - lvl) * (1.0 - 1.0 / cfg.deess_ratio)),
        )
        g_de[n] = 10.0 ** (gr / 20.0)
    delayed = np.concatenate([np.zeros(la_de), sig[:-la_de]]) * g_de
    return delayed[la_de : la_de + orig_eff_len]


def _slot_warming(
    sig: np.ndarray,
    eff_fs: int,
    cfg: OrchestrationConfig,
) -> np.ndarray:
    """Run Slot S5 (LR4 3-band warming core + post-shaper DC blocker)."""
    if cfg.shaper_mode == ShaperMode.BYPASS:
        return sig
    lo_b, rest_b = _lr4_split(sig, eff_fs, cfg.xo_lo_hz)
    core_b, hi_b = _lr4_split(rest_b, eff_fs, cfg.xo_hi_hz)
    lo_b = _butterworth_allpass_2nd(lo_b, eff_fs, cfg.xo_hi_hz)
    core_os = resample_poly(core_b, cfg.sat_os_factor, 1)
    if cfg.shaper_mode == ShaperMode.POLY_H2_H3:
        lim = min(1.2, 1.0 / math.sqrt(3.0 * cfg.poly_a3))
        xc = np.clip(core_os, -lim, lim)
        sh_os = xc + cfg.poly_a2 * (xc**2) - cfg.poly_a3 * (xc**3)
    else:
        tb = math.tanh(cfg.sat_b)
        sh_os = (np.tanh(cfg.sat_g * core_os + cfg.sat_b) - tb) / (
            cfg.sat_g * (1.0 - tb * tb)
        )
    sh = resample_poly(sh_os, 1, cfg.sat_os_factor)[: len(core_b)]
    pole = math.exp(-2.0 * math.pi * cfg.f_dc_post_hz / eff_fs)
    sh = np.asarray(lfilter([1.0, -1.0], [1.0, -pole], sh), dtype=np.float64)
    return lo_b + (1.0 - cfg.warm_wet_mix) * core_b + cfg.warm_wet_mix * sh + hi_b


def _slot_dynamics(
    sig: np.ndarray,
    eff_fs: int,
    cfg: OrchestrationConfig,
) -> np.ndarray:
    """Run Slot S6 (serial FET -> Opto + optional parallel NY compression)."""
    if cfg.fet_enable:
        fet_params = CompressorParams(
            thresh_db=cfg.fet_thresh_db,
            ratio=cfg.fet_ratio,
            knee_db=cfg.fet_knee_db,
            atk_ms=cfg.fet_atk_ms,
            rel_ms=cfg.fet_rel_ms,
        )
        sig = _soft_knee_comp(sig, eff_fs, fet_params, rms_mode=False)

    opto_params = CompressorParams(
        thresh_db=cfg.opto_thresh_db,
        ratio=cfg.opto_ratio,
        knee_db=cfg.opto_knee_db,
        atk_ms=cfg.opto_atk_ms,
        rel_ms=cfg.opto_rel_ms,
    )
    sig_opto = _soft_knee_comp(sig, eff_fs, opto_params, rms_mode=True)
    if cfg.par_blend <= 0.0:
        return sig_opto

    ny_params = CompressorParams(
        thresh_db=cfg.fet_thresh_db - 6.0,
        ratio=FET_RATIO_MAX,
        knee_db=2.0,
        atk_ms=FET_ATK_MIN_MS,
        rel_ms=FET_REL_MIN_MS,
    )
    sig_ny = _soft_knee_comp(sig_opto, eff_fs, ny_params, rms_mode=False)
    return (1.0 - cfg.par_blend) * sig_opto + cfg.par_blend * sig_ny


def _slot_air_and_ir(
    sig: np.ndarray,
    eff_fs: int,
    cfg: OrchestrationConfig,
    *,
    rng_seed: int,
) -> np.ndarray:
    """Run Slot S7 (air high-shelf + deterministic micro-ambience IR)."""
    if cfg.air_enable and cfg.air_gain_db > 0.0:
        sig = _rbj_high_shelf(sig, eff_fs, cfg.air_fc_hz, gain_db=cfg.air_gain_db)
    if cfg.ir_wet <= 0.0:
        return sig
    ir_len = round(0.018 * eff_fs)
    t_ir = np.arange(ir_len, dtype=np.float64) / eff_fs
    ir = np.random.default_rng(rng_seed + 17).standard_normal(ir_len) * np.exp(
        -t_ir / 0.004
    )
    ir[0] = 0.0
    ir /= max(float(np.linalg.norm(ir)), EPS_FLOOR)
    wet = np.convolve(sig, ir, mode="full")[: len(sig)]
    return (1.0 - cfg.ir_wet) * sig + cfg.ir_wet * wet


def _slot_loudness_and_limiter(
    sig: np.ndarray,
    eff_fs: int,
    cfg: OrchestrationConfig,
    *,
    rng_seed: int,
) -> tuple[np.ndarray, float, float]:
    """Run Slot S8 (BS.1770-4 trim) and Slot S9 (4x true-peak limiter + TPDF)."""
    max_makeup_db = (
        6.0
        if cfg.profile
        in (OrchestrationProfile.PRE_EXTRACT, OrchestrationProfile.POST_GEN_TTS)
        else 18.0
    )
    lufs_pre = integrated_lufs(sig, eff_fs)
    trim_db = (
        0.0
        if not math.isfinite(lufs_pre)
        else max(-18.0, min(max_makeup_db, cfg.target_lufs - lufs_pre))
    )
    sig = sig * (10.0 ** (trim_db / 20.0))

    la_lim = max(1, round(eff_fs * cfg.lim_la_ms * 1e-3))
    sig_len = len(sig)
    sig_pad = np.concatenate([sig, np.zeros(la_lim, dtype=np.float64)])
    ceil_lin = 10.0 ** (cfg.tp_ceiling_dbtp / 20.0)
    x_os = resample_poly(sig_pad, LIM_OS_FACTOR, 1)
    pad = (-len(x_os)) % LIM_OS_FACTOR
    if pad:
        x_os = np.pad(x_os, (0, pad))
    peak_base = np.max(np.abs(x_os).reshape(-1, LIM_OS_FACTOR), axis=1)[: len(sig_pad)]
    req_g = np.minimum(1.0, ceil_lin / np.maximum(peak_base, EPS_FLOOR))

    win = la_lim + 1
    w_min_arr = minimum_filter1d(
        req_g,
        size=win,
        origin=(win // 2) - (1 - win % 2),
        mode="nearest",
    )
    a_rl = math.exp(-1.0 / (eff_fs * cfg.lim_rel_ms * 1e-3))
    g_env, g_cur = np.ones_like(sig_pad), 1.0
    for n in range(len(sig_pad)):
        wm = float(w_min_arr[n])
        g_cur = wm if wm < g_cur else a_rl * g_cur + (1.0 - a_rl) * wm
        g_env[n] = g_cur
    g_sm = np.convolve(g_env, np.ones(la_lim) / la_lim, mode="same")
    out_full = np.concatenate([np.zeros(la_lim), sig_pad[:-la_lim]]) * np.minimum(
        g_env,
        g_sm,
    )
    out = out_full[la_lim : la_lim + sig_len]

    tp_post = true_peak_dbtp(out)
    if tp_post > cfg.tp_ceiling_dbtp:
        out = out * (10.0 ** ((cfg.tp_ceiling_dbtp - tp_post) / 20.0))
    if cfg.output_bits in _DITHER_OUTPUT_BITS:
        lsb = 1.0 / float(1 << (cfg.output_bits - 1))
        rng = np.random.default_rng(rng_seed)
        dither = (
            rng.uniform(-0.5, 0.5, len(out)) - rng.uniform(-0.5, 0.5, len(out))
        ) * lsb
        out = np.clip(np.round((out + dither) / lsb) * lsb, -1.0, 1.0 - lsb)
    return out, lufs_pre, trim_db


def execute_orchestration(
    x: np.ndarray,
    cfg: OrchestrationConfig,
    *,
    rng_seed: int = 0,
    preserve_input_sr: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run Slots S0-S9 deterministically and return processed audio plus telemetry.

    Applies causal tail padding equal to (S3 + S9) lookahead and strips the
    exact lookahead shift at exit so output aligns 1:1 with input timing.

    Args:
        x: 1-D finite mono audio array.
        cfg: Validated `OrchestrationConfig`.
        rng_seed: Deterministic PRNG seed for IR and TPDF dither.
        preserve_input_sr: If True, decimate bridged 48 kHz audio back to input SR.

    Returns:
        Tuple of ``(processed_audio, telemetry_dict)``.

    Raises:
        ValueError: If `x` is empty, non-finite, or not 1-D.
    """
    validate_orchestration(cfg)
    sig = np.asarray(x, dtype=np.float64)
    if sig.ndim != 1 or sig.size == 0 or not np.all(np.isfinite(sig)):
        msg = "Input audio must be a non-empty, finite 1-D mono array."
        raise ValueError(msg)

    warming_active = cfg.shaper_mode != ShaperMode.BYPASS
    eff_fs = cfg.fs_hz
    bridged = False
    if cfg.fs_hz < FS_WARMING_MIN_HZ and warming_active:
        sig, eff_fs = resample_poly(sig, 2, 1), FS_WARMING_BRIDGE_HZ
        bridged = True

    orig_eff_len = len(sig)
    la_de = (
        max(1, round(eff_fs * cfg.deess_la_ms * 1e-3))
        if cfg.deess_max_gr_db < 0.0
        else 0
    )
    if la_de > 0:
        sig = np.concatenate([sig, np.zeros(la_de, dtype=np.float64)])

    sig = _slot_dc_hpf_sub(sig, eff_fs, cfg)
    sig = _slot_deess(sig, eff_fs, cfg, orig_eff_len=orig_eff_len, la_de=la_de)
    if cfg.tilt_slope_db_oct < 0.0:
        sig = _rbj_high_shelf(
            sig,
            eff_fs,
            cfg.tilt_pivot_hz,
            gain_db=cfg.tilt_slope_db_oct * 2.0,
        )
    if cfg.dyn_3k5_gain_db < 0.0:
        sig = _rbj_peaking(
            sig,
            eff_fs,
            cfg.dyn_3k5_fc_hz,
            q=1.4,
            gain_db=cfg.dyn_3k5_gain_db,
        )
    sig = _slot_warming(sig, eff_fs, cfg)
    sig = _slot_dynamics(sig, eff_fs, cfg)
    sig = _slot_air_and_ir(sig, eff_fs, cfg, rng_seed=rng_seed)

    if bridged and preserve_input_sr:
        sig = resample_poly(sig, 1, 2)[: len(x)]
        eff_fs = cfg.fs_hz

    out, lufs_pre, trim_db = _slot_loudness_and_limiter(
        sig, eff_fs, cfg, rng_seed=rng_seed
    )
    return out, {
        "effective_fs_hz": float(eff_fs),
        "lufs_pre_trim": lufs_pre,
        "trim_applied_db": trim_db,
        "lufs_post": integrated_lufs(out, eff_fs),
        "true_peak_dbtp": true_peak_dbtp(out),
    }


def apply_pace_if_needed(x: np.ndarray, fs: int, pace: float) -> np.ndarray:
    """Apply optional pitch-preserving time stretch when `pace` differs from 1.0.

    Args:
        x: 1-D mono float64 audio waveform.
        fs: Sample rate in Hz.
        pace: Playback pace multiplier (`1.0` is a no-op).

    Returns:
        Time-stretched (or unchanged) 1-D float64 waveform.
    """
    if abs(pace - 1.0) <= _PACE_UNITY_TOL:
        return x
    from audiostretchy import stretch_audio

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        src = tmp_dir / "in.wav"
        dst = tmp_dir / "out.wav"
        sf.write(str(src), x, fs, subtype="FLOAT")
        stretch_audio(str(src), str(dst), ratio=1.0 / pace)
        y, _ = sf.read(str(dst), dtype="float64")
        return np.asarray(y, dtype=np.float64).reshape(-1)


_MANIFEST_ROW_ADAPTER: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])


def _sync_manifest(in_dir: Path, out_dir: Path) -> None:
    """Copy `manifest.jsonl` to `out_dir` with rewritten WAV paths if present."""
    src_manifest = in_dir / "manifest.jsonl"
    if not src_manifest.is_file():
        return
    dst_manifest = out_dir / "manifest.jsonl"
    out_lines: list[str] = []
    for line_no, raw_line in enumerate(
        src_manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = _MANIFEST_ROW_ADAPTER.validate_json(line)
        except ValidationError as exc:
            msg = f"{src_manifest}:{line_no}: {exc.errors()[0]['msg']}"
            raise ValueError(msg) from exc
        for key in ("wav_path", "wav", "path"):
            if key in row:
                fname = Path(str(row[key]).replace("\\", "/")).name
                row[key] = str(out_dir / fname)
                break
        out_lines.append(json.dumps(row, ensure_ascii=False))
    dst_manifest.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _verify_guard_rejects(cfg: OrchestrationConfig, description: str) -> None:
    """Raise RuntimeError if `validate_orchestration(cfg)` fails to reject `cfg`."""
    try:
        validate_orchestration(cfg)
    except ValueError:
        return
    msg = f"Validation guard failed to reject {description}"
    raise RuntimeError(msg)


def _verify_lr4_flatness() -> None:
    """Verify dry LR4 3-band split + allpass phase compensation stays flat."""
    fs_lr = FS_WARMING_BRIDGE_HZ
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
        if abs(ratio - 1.0) >= _SELF_TEST_LR4_TOL:
            msg = f"LR4 dry magnitude drift at {freq} Hz: ratio={ratio:.4f}"
            raise RuntimeError(msg)


def run_self_test() -> None:
    """Verify all 5 profiles across 24/44.1/48 kHz plus validation invariants.

    Raises:
        RuntimeError: If any profile, sample rate, guard, or LR4 check fails.
    """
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
            if not np.all(np.isfinite(out)):
                msg = f"Non-finite output for {prof.value} @ {fs}"
                raise RuntimeError(msg)
            if m["true_peak_dbtp"] > cfg.tp_ceiling_dbtp + _SELF_TEST_TP_TOL_DB:
                msg = f"TP violation {m['true_peak_dbtp']:.2f} > {cfg.tp_ceiling_dbtp}"
                raise RuntimeError(msg)
            if abs(m["lufs_post"] - cfg.target_lufs) > _SELF_TEST_LUFS_TOL_DB:
                msg = f"LUFS drift {m['lufs_post']:.2f} vs {cfg.target_lufs}"
                raise RuntimeError(msg)
            print(
                f"  {prof.value:<13} @ {fs:5d}Hz -> {int(m['effective_fs_hz']):5d}Hz | "
                f"LUFS={m['lufs_post']:6.2f} (tgt {cfg.target_lufs:5.1f}) | "
                f"TP={m['true_peak_dbtp']:6.2f} dBTP"
            )

    _verify_guard_rejects(
        replace(
            route_profile(OrchestrationProfile.PRE_EXTRACT, _FS_24K), sub_gain_db=-1.0
        ),
        "PRE_EXTRACT sub_gain_db=-1.0",
    )
    _verify_guard_rejects(
        replace(
            route_profile(OrchestrationProfile.BROADCAST_VO, _FS_24K), air_fc_hz=12000.0
        ),
        "24 kHz air_fc_hz=12000.0",
    )
    _verify_lr4_flatness()
    print(
        "PASS: All 5 SPEC-DSP-ORCH-001 profiles, 3 sample rates, and guards verified."
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the standalone CLI parser for `voice_tools.dsp`."""
    parser = argparse.ArgumentParser(
        description="SPEC-DSP-ORCH-001 (Rev 1.0.0) Unified 10-Slot Vocal & TTS Pipeline"
    )
    parser.add_argument("-i", "--input", type=Path, help="Input WAV file or directory")
    parser.add_argument(
        "-o", "--output", type=Path, help="Output WAV file or directory"
    )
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
        help="Optional pitch-preserving pace multiplier before S0 (e.g., 1.20)",
    )
    parser.add_argument(
        "--preserve-sr",
        action="store_true",
        help="Decimate 48 kHz bridged output back to input 24 kHz after Slot S9",
    )
    parser.add_argument(
        "--bits", type=int, choices=list(_VALID_OUTPUT_BITS), default=24
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    """Run the standalone SPEC-DSP-ORCH-001 CLI or self-test."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.input is None or args.output is None:
        parser.error("Provide -i/--input and -o/--output (or --self-test).")

    prof = OrchestrationProfile(args.profile)
    subtype = _SUBTYPE_BY_BITS[args.bits]

    def _process_one(pair: tuple[Path, Path]) -> str:
        src_path, dst_path = pair
        if args.skip_existing and dst_path.is_file():
            return f"SKIP {src_path.name}"
        data, sr = sf.read(str(src_path), dtype="float64")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = apply_pace_if_needed(data, sr, args.pace)
        cfg = replace(route_profile(prof, sr), output_bits=args.bits)
        seed = int.from_bytes(
            hashlib.blake2b(str(src_path).encode("utf-8"), digest_size=4).digest(),
            "little",
        )
        out, m = execute_orchestration(
            data,
            cfg,
            rng_seed=seed,
            preserve_input_sr=args.preserve_sr,
        )
        dst_path.resolve().parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_path), out, int(m["effective_fs_hz"]), subtype=subtype)
        return (
            f"OK {src_path.name} ({sr}->{int(m['effective_fs_hz'])}Hz) | "
            f"LUFS={m['lufs_post']:.2f} | TP={m['true_peak_dbtp']:.2f} dBTP"
        )

    t0 = time.perf_counter()
    if args.input.is_file():
        print(_process_one((args.input, args.output)))
        return

    args.output.mkdir(parents=True, exist_ok=True)
    pairs = [(wav, args.output / wav.name) for wav in sorted(args.input.glob("*.wav"))]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(_process_one, pairs):
            print(msg)
    _sync_manifest(args.input, args.output)
    print(f"Done: {len(pairs)} WAV(s) in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
