"""Local ($0.00) OR-Tools CP-SAT voice tuners for 100m-v2 (11-axis) and 18m-refl (lite)."""

__all__ = [
    "CANDIDATE_TEMPS_18M",
    "EMOTION_TEXTS",
    "EXPRESSIVE_ALPHA_SCALES",
    "EXPRESSIVE_BURES_MIXES",
    "EXPRESSIVE_INTENSITY_SCALES",
    "EXPRESSIVE_TEMPS",
    "NEUTRAL_PROBES_18M",
    "NEUTRAL_TEMPS",
    "NOMINAL_EXPRESSIVE_PCT",
    "WORD_COUNTS",
    "CPSATConstraints",
    "Tune18MConfig",
    "Tune100MConfig",
    "make_tagged_text",
    "run_tune_18m",
    "run_tune_100m",
]

import itertools
import json
import math
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from ortools.sat.python import cp_model

from voice_tools.contracts import (
    GOLDEN_HYBRID_ALPHA,
    GOLDEN_MASTER_PROFILE,
    GOLDEN_RNG,
)
from voice_tools.metrics import (
    LocalVoiceScorer,
    compute_acoustic_similarity,
    compute_dsp_telemetry,
)

if TYPE_CHECKING:
    from pathlib import Path

NOMINAL_EXPRESSIVE_PCT = 75

EMOTION_TEXTS: tuple[tuple[str, str], ...] = (
    ("neutral", "The build finished cleanly and every check came back green."),
    ("happy", "Everything clicked into place on the very first run!"),
    ("amused", "Honestly, watching that bug trip over itself was kind of funny."),
    ("excited", "Wait until you hear how fast the new pipeline runs!"),
    ("curious", "Wait, what happens if we push that threshold a little higher?"),
    ("empathetic", "I know that took forever to track down, take a breather."),
    ("sad", "I really hoped that fix would hold, and it hurts that it did not."),
    ("annoyed", "I already fixed that config twice today, why is it back?"),
    ("angry", "Stop touching the defaults without checking the log first!"),
    ("skeptical", "Sure, it passed once, but let us see it survive a real load."),
    ("sarcastic", "Oh brilliant, another twenty command line flags to memorize."),
)
WORD_COUNTS: dict[str, int] = {axis: len(text.split()) for axis, text in EMOTION_TEXTS}

NEUTRAL_TEMPS: tuple[float, ...] = (0.35, 0.40)
EXPRESSIVE_TEMPS: tuple[float, ...] = (0.35, 0.40)
EXPRESSIVE_BURES_MIXES: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50, 0.65, 0.80)
EXPRESSIVE_ALPHA_SCALES: tuple[float, ...] = (1.00, 1.25)
EXPRESSIVE_INTENSITY_SCALES: tuple[float, ...] = (1.00,)

NEUTRAL_PROBES_18M: tuple[tuple[str, str], ...] = (
    ("build", "The build finished cleanly and every check came back green."),
    (
        "technical",
        "If the cache misses twice, inspect the upstream index before retrying.",
    ),
    (
        "conversational",
        "Toss me a typo, a tricky definition, or a rough sentence and I will clean it up.",
    ),
    (
        "numbers",
        "Three hundred twenty-five samples were queued across four workers at 4:30 PM.",
    ),
)
CANDIDATE_TEMPS_18M: tuple[float, ...] = (
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
)


@dataclass(frozen=True, slots=True)
class CPSATConstraints:
    """Constraint bounds for 100m-v2 11-axis CP-SAT tuning."""

    max_lufs_spread: float = 1.20
    min_mean_alpha_scale: float = 1.00
    min_mean_intensity_scale: float = 0.90
    max_tp_dbtp: float = -1.00
    pitch_min_st: float = -2.5
    pitch_max_st: float = 2.0
    pace_min_ratio: float = 0.85
    pace_max_ratio: float = 1.25


@dataclass(frozen=True, slots=True)
class Tune100MConfig:
    """Inputs and model parameters for `run_tune_100m`."""

    engine_exe: Path
    work_root: Path
    profile_slug: str
    ref_wav: Path
    tuning_out: Path
    tts_model: str = "100m-v2"
    master_profile: str = GOLDEN_MASTER_PROFILE


@dataclass(frozen=True, slots=True)
class Tune18MConfig:
    """Inputs and mastering parameters for `run_tune_18m`."""

    engine_exe: Path
    work_root: Path
    profile_slug: str
    ref_wav: Path
    tuning_out: Path
    master_profile: str = GOLDEN_MASTER_PROFILE


def make_tagged_text(axis: str, sentence: str, intensity_scale: float) -> str:
    """Format an emotion-tagged synthesis prompt for the Rust `speak-batch` CLI.

    Args:
        axis: Emotion axis name.
        sentence: Spoken text payload.
        intensity_scale: Multiplier applied to `NOMINAL_EXPRESSIVE_PCT`.

    Returns:
        Tagged prompt string understood by `emotion-mlp-lab.exe`.
    """
    if axis == "neutral":
        return f"[<neutral 50%> {sentence}]"
    eff_pct = max(1, min(100, round(NOMINAL_EXPRESSIVE_PCT * intensity_scale)))
    return f"[<{axis} {eff_pct}%> {sentence}]"


def _build_candidate_grid() -> dict[str, list[dict[str, float]]]:
    """Generate the per-axis hyperparameter grid for 100m-v2 tuning."""
    expressive_combos = list(
        itertools.product(
            EXPRESSIVE_BURES_MIXES,
            EXPRESSIVE_INTENSITY_SCALES,
            EXPRESSIVE_ALPHA_SCALES,
            EXPRESSIVE_TEMPS,
        )
    )
    grid: dict[str, list[dict[str, float]]] = {}
    for axis, _ in EMOTION_TEXTS:
        if axis == "neutral":
            grid[axis] = [
                {
                    "temp": temp,
                    "hybrid_alpha_scale": 1.00,
                    "intensity_scale": 1.00,
                    "bures_mix": 1.00,
                }
                for temp in NEUTRAL_TEMPS
            ]
        else:
            grid[axis] = [
                {
                    "temp": temp,
                    "hybrid_alpha_scale": alpha,
                    "intensity_scale": intensity,
                    "bures_mix": bures_mix,
                }
                for bures_mix, intensity, alpha, temp in expressive_combos
            ]
    return grid


def _annotate_prosody_relative_to_neutral(
    scored: dict[str, list[dict[str, Any]]],
) -> tuple[float, float]:
    """Annotate pitch shift (semitones) and pace ratio relative to neutral median."""
    neut_cands = scored["neutral"]
    neut_f0s = [
        c["f0_median_hz"] for c in neut_cands if c.get("f0_median_hz", 0.0) > 0.0
    ]
    neutral_f0 = float(np.median(neut_f0s)) if neut_f0s else 180.0

    neut_wc = WORD_COUNTS["neutral"]
    neut_mpws = [
        (c["duration_s"] * 1000.0) / neut_wc
        for c in neut_cands
        if c.get("duration_s", 0.0) > 0.0
    ]
    neutral_mpw = float(np.median(neut_mpws)) if neut_mpws else 350.0

    for axis, cands in scored.items():
        wc = WORD_COUNTS[axis]
        for cand in cands:
            f0 = float(cand.get("f0_median_hz", 0.0))
            pitch_st = (
                12.0 * math.log2(f0 / neutral_f0)
                if (f0 > 0.0 and neutral_f0 > 0.0)
                else 0.0
            )
            mpw = (float(cand.get("duration_s", 0.0)) * 1000.0) / max(wc, 1)
            pace_ratio = mpw / neutral_mpw if neutral_mpw > 0.0 else 1.0
            cand["pitch_st"] = round(pitch_st, 2)
            cand["ms_per_word"] = round(mpw, 1)
            cand["pace_ratio"] = round(pace_ratio, 3)

    return round(neutral_f0, 1), round(neutral_mpw, 1)


def _select_allowed_indices(
    axis: str,
    cands: list[dict[str, Any]],
    bounds: CPSATConstraints,
) -> tuple[set[int], bool, bool, str | None]:
    """Filter candidate indices by true peak, pitch, and pace feasibility."""
    safe = {
        ci for ci, c in enumerate(cands) if c["true_peak_dbtp"] <= bounds.max_tp_dbtp
    }
    if not safe:
        safe = set(range(len(cands)))
    if axis == "neutral":
        return safe, False, False, None

    in_pitch = {
        ci
        for ci in safe
        if bounds.pitch_min_st <= cands[ci]["pitch_st"] <= bounds.pitch_max_st
    }
    in_pace = {
        ci
        for ci in safe
        if bounds.pace_min_ratio <= cands[ci]["pace_ratio"] <= bounds.pace_max_ratio
    }
    in_both = in_pitch & in_pace
    if in_both:
        return in_both, True, True, None
    if in_pitch:
        return in_pitch, True, False, f"{axis}(pace)"
    if in_pace:
        return in_pace, False, True, f"{axis}(pitch)"
    return safe, False, False, f"{axis}(pitch+pace)"


def _candidate_objective_pts(
    axis: str,
    cand: dict[str, Any],
    bounds: CPSATConstraints,
) -> int:
    """Compute integer CP-SAT objective points for a single 100m-v2 candidate."""
    u_pts = round(cand["utmos_score"] * 1000)
    e_pts = round(cand["ecapa_cos_sim"] * 2000)
    if axis == "neutral":
        return u_pts + e_pts

    penalty = 0
    st = cand["pitch_st"]
    if st > bounds.pitch_max_st:
        penalty += round((st - bounds.pitch_max_st) * 180)
    elif st < bounds.pitch_min_st:
        penalty += round((bounds.pitch_min_st - st) * 180)

    pr = cand["pace_ratio"]
    if pr < bounds.pace_min_ratio:
        penalty += round((bounds.pace_min_ratio - pr) * 2500)
    elif pr > bounds.pace_max_ratio:
        penalty += round((pr - bounds.pace_max_ratio) * 2500)
    return u_pts + e_pts - penalty


def _add_axis_vars_and_bounds(
    model: cp_model.CpModel,
    axes: list[str],
    scored: dict[str, list[dict[str, Any]]],
    *,
    bounds: CPSATConstraints,
) -> tuple[dict[tuple[str, int], cp_model.IntVar], int, int, list[str]]:
    """Create per-axis boolean selection variables and enforce allowed candidates."""
    x: dict[tuple[str, int], cp_model.IntVar] = {}
    hard_pitch = 0
    hard_pace = 0
    soft_fallbacks: list[str] = []
    for axis in axes:
        cands = scored[axis]
        for ci in range(len(cands)):
            x[(axis, ci)] = model.new_bool_var(f"x_{axis}_{ci}")
        model.add(sum(x[(axis, ci)] for ci in range(len(cands))) == 1)
        allowed, is_hp, is_hpa, fallback = _select_allowed_indices(axis, cands, bounds)
        hard_pitch += int(is_hp)
        hard_pace += int(is_hpa)
        if fallback is not None:
            soft_fallbacks.append(fallback)
        for ci in range(len(cands)):
            if ci not in allowed:
                model.add(x[(axis, ci)] == 0)
    return x, hard_pitch, hard_pace, soft_fallbacks


def _extract_chosen_candidates(
    solver: cp_model.CpSolver,
    axes: list[str],
    scored: dict[str, list[dict[str, Any]]],
    *,
    x: dict[tuple[str, int], cp_model.IntVar],
) -> dict[str, dict[str, Any]]:
    """Extract the selected candidate per axis from a solved CP-SAT model."""
    chosen: dict[str, dict[str, Any]] = {}
    for axis in axes:
        for ci, cand in enumerate(scored[axis]):
            if solver.Value(x[(axis, ci)]) == 1:
                chosen[axis] = cand
                break
    return chosen


def _attempt_cpsat_100m(
    scored: dict[str, list[dict[str, Any]]],
    bounds: CPSATConstraints,
    spread_limit: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]] | None:
    """Build and solve one 100m-v2 CP-SAT instance for a given LUFS spread cap."""
    axes = [axis for axis, _ in EMOTION_TEXTS]
    expressive_axes = [a for a in axes if a != "neutral"]
    model = cp_model.CpModel()
    x, hard_pitch, hard_pace, soft_fallbacks = _add_axis_vars_and_bounds(
        model, axes, scored, bounds=bounds
    )

    lufs_min_var = model.new_int_var(-6000, 0, "lufs_min")
    lufs_max_var = model.new_int_var(-6000, 0, "lufs_max")
    for axis in axes:
        lufs_expr = sum(
            x[(axis, ci)] * round(c["lufs_i"] * 100)
            for ci, c in enumerate(scored[axis])
        )
        model.add(lufs_min_var <= lufs_expr)
        model.add(lufs_max_var >= lufs_expr)

    spread_expr = lufs_max_var - lufs_min_var
    model.add(spread_expr <= round(spread_limit * 100))

    alpha_terms: list[Any] = []
    intensity_terms: list[Any] = []
    for axis in expressive_axes:
        for ci, cand in enumerate(scored[axis]):
            alpha_terms.append(x[(axis, ci)] * round(cand["hybrid_alpha_scale"] * 100))
            intensity_terms.append(x[(axis, ci)] * round(cand["intensity_scale"] * 100))

    alpha_sum_expr = sum(alpha_terms)
    model.add(
        alpha_sum_expr
        >= round(bounds.min_mean_alpha_scale * 100 * len(expressive_axes))
    )
    model.add(
        sum(intensity_terms)
        >= round(bounds.min_mean_intensity_scale * 100 * len(expressive_axes))
    )

    obj_terms: list[Any] = []
    for axis in axes:
        for ci, cand in enumerate(scored[axis]):
            obj_terms.append(
                x[(axis, ci)] * _candidate_objective_pts(axis, cand, bounds)
            )
    model.maximize(sum(obj_terms) - 2 * spread_expr + alpha_sum_expr)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 5.0
    solver.parameters.num_search_workers = 4
    t0 = time.perf_counter()
    status = solver.Solve(model)
    solve_ms = (time.perf_counter() - t0) * 1000.0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    chosen = _extract_chosen_candidates(solver, axes, scored, x=x)
    return chosen, {
        "status": solver.StatusName(status),
        "solve_ms": round(solve_ms, 2),
        "lufs_spread_limit_used": spread_limit,
        "achieved_lufs_spread": round(
            (solver.Value(lufs_max_var) - solver.Value(lufs_min_var)) / 100.0,
            2,
        ),
        "hard_pitch_axes": hard_pitch,
        "hard_pace_axes": hard_pace,
        "soft_fallback_axes": soft_fallbacks,
    }


def _solve_cpsat_100m(
    scored: dict[str, list[dict[str, Any]]],
    bounds: CPSATConstraints | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Solve 100m-v2 CP-SAT tuning with progressive LUFS spread relaxation."""
    active_bounds = bounds if bounds is not None else CPSATConstraints()
    spread_schedule = (
        active_bounds.max_lufs_spread,
        active_bounds.max_lufs_spread + 0.5,
        active_bounds.max_lufs_spread + 1.0,
        4.0,
        10.0,
    )
    for spread_limit in spread_schedule:
        result = _attempt_cpsat_100m(scored, active_bounds, spread_limit)
        if result is not None:
            return result
    msg = "CP-SAT 100m-v2 solver failed to find a feasible tuning assignment."
    raise RuntimeError(msg)


def _run_speak_batch_checked(
    cmd: list[str],
    work_root: Path,
    label: str,
    *,
    timeout_s: float = 1800.0,
) -> None:
    """Execute `emotion-mlp-lab.exe speak-batch` with a timeout and raise on error."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"{label} speak-batch timed out after {timeout_s:.0f}s: {' '.join(cmd)}"
        raise RuntimeError(msg) from exc
    if proc.returncode != 0:
        msg = (
            f"{label} speak-batch failed (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
        raise RuntimeError(msg)


def _build_100m_jobs(
    sweep_dir: Path,
    master_profile: str,
) -> tuple[list[dict[str, Any]], list[tuple[str, int, dict[str, float], Path]]]:
    """Create `jobs.jsonl` entries and candidate metadata for 100m-v2 tuning."""
    grid = _build_candidate_grid()
    text_by_axis = dict(EMOTION_TEXTS)
    jobs: list[dict[str, Any]] = []
    meta: list[tuple[str, int, dict[str, float], Path]] = []
    for axis, _ in EMOTION_TEXTS:
        for ci, cand in enumerate(grid[axis]):
            t_slug = round(cand["temp"] * 100)
            a_slug = round(cand["hybrid_alpha_scale"] * 100)
            i_slug = round(cand["intensity_scale"] * 100)
            bm_slug = round(cand["bures_mix"] * 100)
            tagged = make_tagged_text(axis, text_by_axis[axis], cand["intensity_scale"])
            wav_path = (
                sweep_dir
                / f"{axis}_t{t_slug:02d}_a{a_slug:03d}_i{i_slug:03d}_bm{bm_slug:03d}.wav"
            )
            jobs.append(
                {
                    "out_wav": str(wav_path),
                    "tagged_text": tagged,
                    "steer_mode": "bures",
                    "hybrid_mode": "dual-hybrid",
                    "hybrid_alpha": round(
                        GOLDEN_HYBRID_ALPHA * cand["hybrid_alpha_scale"],
                        4,
                    ),
                    "bures_mix": cand["bures_mix"],
                    "master_profile": master_profile,
                    "temp": cand["temp"],
                    "rng": GOLDEN_RNG,
                }
            )
            meta.append((axis, ci, cand, wav_path))
    return jobs, meta


def _score_100m_candidates(
    meta: list[tuple[str, int, dict[str, float], Path]],
    ref_wav: Path,
    scorer: LocalVoiceScorer,
) -> dict[str, list[dict[str, Any]]]:
    """Score every rendered 100m-v2 clip with DSP, MFCC/F0, ECAPA, and UTMOS."""
    scored: dict[str, list[dict[str, Any]]] = {axis: [] for axis, _ in EMOTION_TEXTS}
    for axis, ci, cand, wav_path in meta:
        dsp = compute_dsp_telemetry(wav_path, f"{axis}_{ci}")
        ac = compute_acoustic_similarity(wav_path, ref_wav)
        obj = scorer.score_clip(wav_path, ref_wav)
        scored[axis].append(
            {
                "temp": cand["temp"],
                "hybrid_alpha_scale": cand["hybrid_alpha_scale"],
                "intensity_scale": cand["intensity_scale"],
                "bures_mix": cand["bures_mix"],
                "effective_alpha": round(
                    GOLDEN_HYBRID_ALPHA * cand["hybrid_alpha_scale"],
                    4,
                ),
                "ecapa_cos_sim": round(float(obj.get("ecapa_cos_sim", 0.0)), 4),
                "utmos_score": round(float(obj.get("utmos_score", 0.0)), 4),
                "lufs_i": round(float(dsp.lufs_i), 2),
                "true_peak_dbtp": round(float(dsp.true_peak_dbtp), 2),
                "duration_s": round(float(dsp.duration_s), 2),
                "mcd_db": round(float(ac.mcd_db), 2),
                "f0_median_hz": round(float(ac.f0_median_hz), 1),
            }
        )
    return scored


def run_tune_100m(cfg: Tune100MConfig, scorer: LocalVoiceScorer) -> Path:
    """Run one-load CP-SAT tuning for 100m-v2 (dual-hybrid) and write `tuning.json`.

    Args:
        cfg: Frozen `Tune100MConfig` with paths and model settings.
        scorer: Pre-initialized `LocalVoiceScorer` instance.

    Returns:
        Path to the written `tuning.json` file.
    """
    sweep_dir = cfg.work_root / "temp" / f"tune_{cfg.profile_slug}"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    jobs, meta = _build_100m_jobs(sweep_dir, cfg.master_profile)

    jobs_path = sweep_dir / "jobs.jsonl"
    jobs_path.write_text(
        "\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8"
    )

    # Ensure no pre-existing tuning.json biases the sweep
    existing_tuning = cfg.work_root / "profiles" / cfg.profile_slug / "tuning.json"
    if existing_tuning.is_file():
        existing_tuning.unlink()

    cmd = [
        str(cfg.engine_exe),
        "speak-batch",
        str(jobs_path),
        "--profile",
        cfg.profile_slug,
        "--tts-model",
        cfg.tts_model,
        "--quant",
        "f32",
    ]
    print(
        f"  Rendering {len(jobs)} dual-hybrid candidate clips ({cfg.tts_model}, $0.00 local)..."
    )
    t0 = time.perf_counter()
    _run_speak_batch_checked(cmd, cfg.work_root, "100m-v2 tune")
    print(
        f"  Rendered {len(jobs)} clips in {time.perf_counter() - t0:.1f}s. Scoring with ECAPA + UTMOS..."
    )

    t_sc = time.perf_counter()
    scored = _score_100m_candidates(meta, cfg.ref_wav, scorer)
    print(f"  Scored {len(meta)} clips in {time.perf_counter() - t_sc:.1f}s.")

    _annotate_prosody_relative_to_neutral(scored)
    chosen, solver_info = _solve_cpsat_100m(scored)

    tuning_payload: dict[str, Any] = {
        "_comment": (
            f"CP-SAT dual-hybrid tuned ({solver_info['status']}, "
            f"{solver_info['solve_ms']} ms) on "
            f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        ),
    }
    for axis, _ in EMOTION_TEXTS:
        cand = chosen[axis]
        tuning_payload[axis] = {
            "intensity_scale": cand["intensity_scale"],
            "hybrid_alpha_scale": cand["hybrid_alpha_scale"],
            "bures_mix": cand["bures_mix"],
            "temp": cand["temp"],
        }

    cfg.tuning_out.parent.mkdir(parents=True, exist_ok=True)
    cfg.tuning_out.write_text(
        json.dumps(tuning_payload, indent=2) + "\n", encoding="utf-8"
    )
    mean_u = float(np.mean([chosen[a]["utmos_score"] for a, _ in EMOTION_TEXTS]))
    mean_e = float(np.mean([chosen[a]["ecapa_cos_sim"] for a, _ in EMOTION_TEXTS]))
    print(
        f"  PASS [100m-v2 CP-SAT]: UTMOS={mean_u:.3f} ECAPA_raw={mean_e:.4f} "
        f"LUFS_spread={solver_info['achieved_lufs_spread']:.2f} LU -> {cfg.tuning_out.name}"
    )
    return cfg.tuning_out


def _solve_cpsat_18m(
    agg_rows: list[dict[str, Any]],
    *,
    max_lufs_spread: float = 1.5,
    max_tp_dbtp: float = -1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the optimal 18m-refl sampling temperature via CP-SAT."""
    spread_schedule = (
        max_lufs_spread,
        max_lufs_spread + 0.5,
        max_lufs_spread + 1.0,
        4.0,
        10.0,
    )
    for spread_limit in spread_schedule:
        model = cp_model.CpModel()
        xs = [model.new_bool_var(f"t_{i}") for i in range(len(agg_rows))]
        model.add(sum(xs) == 1)

        safe_indices = {
            i for i, r in enumerate(agg_rows) if r["max_tp_dbtp"] <= max_tp_dbtp
        }
        if not safe_indices:
            safe_indices = set(range(len(agg_rows)))
        spread_ok = {
            i for i in safe_indices if float(agg_rows[i]["lufs_spread"]) <= spread_limit
        }
        if not spread_ok:
            continue
        for i in range(len(agg_rows)):
            if i not in spread_ok:
                model.add(xs[i] == 0)

        obj_terms = [
            round(
                1200.0 * r["mean_utmos"]
                + 2500.0 * r["mean_ecapa"]
                - 120.0 * r["lufs_spread"]
                - 40.0 * r["mean_mcd_db"]
            )
            * xs[i]
            for i, r in enumerate(agg_rows)
        ]
        model.maximize(sum(obj_terms))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 5.0
        t0 = time.perf_counter()
        status = solver.Solve(model)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            idx = next(i for i, v in enumerate(xs) if solver.Value(v) == 1)
            return agg_rows[idx], {
                "status": solver.StatusName(status),
                "solve_ms": round(solve_ms, 2),
                "applied_max_lufs_spread": spread_limit,
            }
    msg = "CP-SAT 18m-refl solver failed to find a feasible temperature."
    raise RuntimeError(msg)


def _score_18m_candidates(
    meta: list[tuple[float, str, Path]],
    ref_wav: Path,
    scorer: LocalVoiceScorer,
) -> list[dict[str, Any]]:
    """Score and aggregate 18m-refl candidate clips by sampling temperature."""
    by_temp: dict[float, list[dict[str, Any]]] = {t: [] for t in CANDIDATE_TEMPS_18M}
    for temp, probe_id, wav_path in meta:
        dsp = compute_dsp_telemetry(wav_path, f"t{round(temp * 100)}_{probe_id}")
        ac = compute_acoustic_similarity(wav_path, ref_wav)
        obj = scorer.score_clip(wav_path, ref_wav)
        by_temp[temp].append(
            {
                "ecapa_cos_sim": round(float(obj.get("ecapa_cos_sim", 0.0)), 4),
                "utmos_score": round(float(obj.get("utmos_score", 0.0)), 4),
                "lufs_i": round(float(dsp.lufs_i), 2),
                "true_peak_dbtp": round(float(dsp.true_peak_dbtp), 2),
                "mcd_db": round(float(ac.mcd_db), 2),
            }
        )

    agg_rows: list[dict[str, Any]] = []
    for temp in CANDIDATE_TEMPS_18M:
        rows = by_temp[temp]
        lufs_vals = [r["lufs_i"] for r in rows]
        agg_rows.append(
            {
                "temp": temp,
                "mean_ecapa": round(
                    float(np.mean([r["ecapa_cos_sim"] for r in rows])), 4
                ),
                "mean_utmos": round(
                    float(np.mean([r["utmos_score"] for r in rows])), 4
                ),
                "mean_lufs": round(float(np.mean(lufs_vals)), 2),
                "lufs_spread": round(float(max(lufs_vals) - min(lufs_vals)), 2),
                "max_tp_dbtp": round(float(max(r["true_peak_dbtp"] for r in rows)), 2),
                "mean_mcd_db": round(float(np.mean([r["mcd_db"] for r in rows])), 2),
            }
        )
    return agg_rows


def run_tune_18m(cfg: Tune18MConfig, scorer: LocalVoiceScorer) -> Path:
    """Run one-load 32-clip CP-SAT tuning for 18m-refl lite fallback.

    Args:
        cfg: Frozen `Tune18MConfig` with paths and mastering settings.
        scorer: Pre-initialized `LocalVoiceScorer` instance.

    Returns:
        Path to the written `tuning_18m.json` file.
    """
    sweep_dir = cfg.work_root / "temp" / f"tune_18m_{cfg.profile_slug}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    meta: list[tuple[float, str, Path]] = []
    for temp in CANDIDATE_TEMPS_18M:
        t_slug = round(temp * 100)
        for probe_id, sentence in NEUTRAL_PROBES_18M:
            wav_path = sweep_dir / f"t{t_slug:02d}_{probe_id}.wav"
            jobs.append(
                {
                    "out_wav": str(wav_path),
                    "tagged_text": f"[<neutral 50%> {sentence}]",
                    "steer_mode": "bures",
                    "hybrid_mode": "seed-only",
                    "master_profile": cfg.master_profile,
                    "temp": temp,
                    "rng": GOLDEN_RNG,
                }
            )
            meta.append((temp, probe_id, wav_path))

    jobs_path = sweep_dir / "jobs.jsonl"
    jobs_path.write_text(
        "\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8"
    )

    # Temporarily hide 100m tuning.json if present so 18m sweep uses explicit temps
    tuning_100m = cfg.work_root / "profiles" / cfg.profile_slug / "tuning.json"
    backup = cfg.work_root / "profiles" / cfg.profile_slug / "tuning.json.bak_18m"
    moved = False
    if tuning_100m.is_file():
        tuning_100m.replace(backup)
        moved = True

    try:
        cmd = [
            str(cfg.engine_exe),
            "speak-batch",
            str(jobs_path),
            "--profile",
            cfg.profile_slug,
            "--tts-model",
            "18m-refl",
            "--quant",
            "f32",
        ]
        print(
            f"  Rendering {len(jobs)} candidate clips (18m-refl lite, $0.00 local)..."
        )
        t0 = time.perf_counter()
        _run_speak_batch_checked(cmd, cfg.work_root, "18m-refl tune")
        print(
            f"  Rendered {len(jobs)} clips in {time.perf_counter() - t0:.1f}s. Scoring..."
        )
    finally:
        if moved and backup.is_file():
            backup.replace(tuning_100m)

    agg_rows = _score_18m_candidates(meta, cfg.ref_wav, scorer)
    chosen, solver_info = _solve_cpsat_18m(agg_rows)
    payload = {
        "schema_version": 1,
        "profile": cfg.profile_slug,
        "model": "18m-refl",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "solver": solver_info,
        "recommended": {
            "temp": chosen["temp"],
            "noise_clamp": 0.0,
            "rng_norm_cap": 7.2,
            "eos_threshold": -4.0,
            "master_profile": cfg.master_profile,
        },
        "candidates": agg_rows,
    }
    cfg.tuning_out.parent.mkdir(parents=True, exist_ok=True)
    cfg.tuning_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"  PASS [18m-refl CP-SAT]: temp={chosen['temp']:.2f} "
        f"UTMOS={chosen['mean_utmos']:.3f} ECAPA={chosen['mean_ecapa']:.4f} "
        f"-> {cfg.tuning_out.name}"
    )
    return cfg.tuning_out
