"""Local ($0.00) OR-Tools CP-SAT voice tuners for 100m-v2 (11-axis) and 18m-refl (lite)."""

from __future__ import annotations

import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from ortools.sat.python import cp_model

from voice_tools.contracts import GOLDEN_HYBRID_ALPHA, GOLDEN_MASTER_PROFILE, GOLDEN_RNG
from voice_tools.metrics import (
    LocalVoiceScorer,
    compute_acoustic_similarity,
    compute_dsp_telemetry,
)

NOMINAL_EXPRESSIVE_PCT = 75

EMOTION_TEXTS: list[tuple[str, str]] = [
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
]
WORD_COUNTS: dict[str, int] = {axis: len(text.split()) for axis, text in EMOTION_TEXTS}

NEUTRAL_TEMPS = [0.35, 0.40]
EXPRESSIVE_TEMPS = [0.35, 0.40]
EXPRESSIVE_BURES_MIXES = [0.15, 0.25, 0.35, 0.50, 0.65, 0.80]
EXPRESSIVE_ALPHA_SCALES = [1.00, 1.25]
EXPRESSIVE_INTENSITY_SCALES = [1.00]

NEUTRAL_PROBES_18M: list[tuple[str, str]] = [
    ("build", "The build finished cleanly and every check came back green."),
    ("technical", "If the cache misses twice, inspect the upstream index before retrying."),
    ("conversational", "Toss me a typo, a tricky definition, or a rough sentence and I will clean it up."),
    ("numbers", "Three hundred twenty-five samples were queued across four workers at 4:30 PM."),
]
CANDIDATE_TEMPS_18M: list[float] = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def _make_tagged_text(axis: str, sentence: str, intensity_scale: float) -> str:
    if axis == "neutral":
        return f"[<neutral 50%> {sentence}]"
    eff_pct = max(1, min(100, int(round(NOMINAL_EXPRESSIVE_PCT * intensity_scale))))
    return f"[<{axis} {eff_pct}%> {sentence}]"


def _build_candidate_grid() -> dict[str, list[dict[str, float]]]:
    grid: dict[str, list[dict[str, float]]] = {}
    for axis, _ in EMOTION_TEXTS:
        if axis == "neutral":
            grid[axis] = [
                {"temp": t, "hybrid_alpha_scale": 1.00, "intensity_scale": 1.00, "bures_mix": 1.00}
                for t in NEUTRAL_TEMPS
            ]
        else:
            grid[axis] = [
                {"temp": t, "hybrid_alpha_scale": a, "intensity_scale": i, "bures_mix": bm}
                for bm in EXPRESSIVE_BURES_MIXES
                for i in EXPRESSIVE_INTENSITY_SCALES
                for a in EXPRESSIVE_ALPHA_SCALES
                for t in EXPRESSIVE_TEMPS
            ]
    return grid


def _annotate_prosody_relative_to_neutral(scored: dict[str, list[dict[str, Any]]]) -> tuple[float, float]:
    neut_cands = scored["neutral"]
    neut_f0s = [c["f0_median_hz"] for c in neut_cands if c.get("f0_median_hz", 0.0) > 0.0]
    neutral_f0 = float(np.median(neut_f0s)) if neut_f0s else 180.0

    neut_wc = WORD_COUNTS["neutral"]
    neut_mpws = [(c["duration_s"] * 1000.0) / neut_wc for c in neut_cands if c.get("duration_s", 0.0) > 0.0]
    neutral_mpw = float(np.median(neut_mpws)) if neut_mpws else 350.0

    for axis, cands in scored.items():
        wc = WORD_COUNTS[axis]
        for c in cands:
            f0 = float(c.get("f0_median_hz", 0.0))
            pitch_st = 12.0 * math.log2(f0 / neutral_f0) if (f0 > 0.0 and neutral_f0 > 0.0) else 0.0
            mpw = (float(c.get("duration_s", 0.0)) * 1000.0) / max(wc, 1)
            pace_ratio = mpw / neutral_mpw if neutral_mpw > 0.0 else 1.0
            c["pitch_st"] = round(pitch_st, 2)
            c["ms_per_word"] = round(mpw, 1)
            c["pace_ratio"] = round(pace_ratio, 3)

    return round(neutral_f0, 1), round(neutral_mpw, 1)


def _solve_cpsat_100m(
    scored: dict[str, list[dict[str, Any]]],
    max_lufs_spread: float = 1.20,
    min_mean_alpha_scale: float = 1.00,
    min_mean_intensity_scale: float = 0.90,
    max_tp_dbtp: float = -1.00,
    pitch_min_st: float = -2.5,
    pitch_max_st: float = 2.0,
    pace_min_ratio: float = 0.85,
    pace_max_ratio: float = 1.25,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    axes = [axis for axis, _ in EMOTION_TEXTS]
    expressive_axes = [a for a in axes if a != "neutral"]
    spread_schedule = [max_lufs_spread, max_lufs_spread + 0.5, max_lufs_spread + 1.0, 4.0, 10.0]

    for spread_limit in spread_schedule:
        model = cp_model.CpModel()
        x: dict[tuple[str, int], cp_model.IntVar] = {}
        hard_pitch_axes: list[str] = []
        hard_pace_axes: list[str] = []
        soft_fallback_axes: list[str] = []

        for axis in axes:
            cands = scored[axis]
            for ci in range(len(cands)):
                x[(axis, ci)] = model.NewBoolVar(f"x_{axis}_{ci}")
            model.Add(sum(x[(axis, ci)] for ci in range(len(cands))) == 1)

            safe_indices = {ci for ci, c in enumerate(cands) if c["true_peak_dbtp"] <= max_tp_dbtp}
            if not safe_indices:
                safe_indices = set(range(len(cands)))

            if axis != "neutral":
                in_pitch = {ci for ci in safe_indices if pitch_min_st <= cands[ci]["pitch_st"] <= pitch_max_st}
                in_pace = {ci for ci in safe_indices if pace_min_ratio <= cands[ci]["pace_ratio"] <= pace_max_ratio}
                in_both = in_pitch & in_pace
                if in_both:
                    allowed = in_both
                    hard_pitch_axes.append(axis)
                    hard_pace_axes.append(axis)
                elif in_pitch:
                    allowed = in_pitch
                    hard_pitch_axes.append(axis)
                    soft_fallback_axes.append(f"{axis}(pace)")
                elif in_pace:
                    allowed = in_pace
                    hard_pace_axes.append(axis)
                    soft_fallback_axes.append(f"{axis}(pitch)")
                else:
                    allowed = safe_indices
                    soft_fallback_axes.append(f"{axis}(pitch+pace)")
            else:
                allowed = safe_indices

            for ci in range(len(cands)):
                if ci not in allowed:
                    model.Add(x[(axis, ci)] == 0)

        lufs_min_var = model.NewIntVar(-6000, 0, "lufs_min")
        lufs_max_var = model.NewIntVar(-6000, 0, "lufs_max")
        for axis in axes:
            lufs_expr = sum(
                x[(axis, ci)] * int(round(c["lufs_i"] * 100))
                for ci, c in enumerate(scored[axis])
            )
            model.Add(lufs_min_var <= lufs_expr)
            model.Add(lufs_max_var >= lufs_expr)

        spread_expr = lufs_max_var - lufs_min_var
        model.Add(spread_expr <= int(round(spread_limit * 100)))

        min_alpha_sum = int(round(min_mean_alpha_scale * 100 * len(expressive_axes)))
        alpha_sum_expr = sum(
            x[(axis, ci)] * int(round(c["hybrid_alpha_scale"] * 100))
            for axis in expressive_axes
            for ci, c in enumerate(scored[axis])
        )
        model.Add(alpha_sum_expr >= min_alpha_sum)

        min_intensity_sum = int(round(min_mean_intensity_scale * 100 * len(expressive_axes)))
        intensity_sum_expr = sum(
            x[(axis, ci)] * int(round(c["intensity_scale"] * 100))
            for axis in expressive_axes
            for ci, c in enumerate(scored[axis])
        )
        model.Add(intensity_sum_expr >= min_intensity_sum)

        obj_terms = []
        for axis in axes:
            for ci, c in enumerate(scored[axis]):
                u_pts = int(round(c["utmos_score"] * 1000))
                e_pts = int(round(c["ecapa_cos_sim"] * 2000))
                penalty = 0
                if axis != "neutral":
                    st = c["pitch_st"]
                    if st > pitch_max_st:
                        penalty += int(round((st - pitch_max_st) * 180))
                    elif st < pitch_min_st:
                        penalty += int(round((pitch_min_st - st) * 180))
                    pr = c["pace_ratio"]
                    if pr < pace_min_ratio:
                        penalty += int(round((pace_min_ratio - pr) * 2500))
                    elif pr > pace_max_ratio:
                        penalty += int(round((pr - pace_max_ratio) * 2500))
                obj_terms.append(x[(axis, ci)] * (u_pts + e_pts - penalty))

        model.Maximize(sum(obj_terms) - 2 * spread_expr + alpha_sum_expr)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 5.0
        solver.parameters.num_search_workers = 4
        t0 = time.perf_counter()
        status = solver.Solve(model)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            chosen: dict[str, dict[str, Any]] = {}
            for axis in axes:
                for ci, c in enumerate(scored[axis]):
                    if solver.Value(x[(axis, ci)]) == 1:
                        chosen[axis] = c
                        break
            return chosen, {
                "status": solver.StatusName(status),
                "solve_ms": round(solve_ms, 2),
                "lufs_spread_limit_used": spread_limit,
                "achieved_lufs_spread": round(
                    (solver.Value(lufs_max_var) - solver.Value(lufs_min_var)) / 100.0, 2
                ),
                "hard_pitch_axes": len(hard_pitch_axes),
                "hard_pace_axes": len(hard_pace_axes),
                "soft_fallback_axes": soft_fallback_axes,
            }

    raise RuntimeError("CP-SAT 100m-v2 solver failed to find a feasible tuning assignment.")


def run_tune_100m(
    engine_exe: Path,
    work_root: Path,
    profile_slug: str,
    ref_wav: Path,
    tuning_out: Path,
    scorer: LocalVoiceScorer,
    tts_model: str = "100m-v2",
    master_profile: str = GOLDEN_MASTER_PROFILE,
) -> Path:
    """Run one-load CP-SAT tuning for 100m-v2 (unified dual-hybrid) and write `tuning.json`."""
    sweep_dir = work_root / "temp" / f"tune_{profile_slug}"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    grid = _build_candidate_grid()
    text_by_axis = dict(EMOTION_TEXTS)

    jobs: list[dict[str, Any]] = []

    meta: list[tuple[str, int, dict[str, float], Path]] = []
    for axis, _ in EMOTION_TEXTS:
        for ci, cand in enumerate(grid[axis]):
            t_slug = int(round(cand["temp"] * 100))
            a_slug = int(round(cand["hybrid_alpha_scale"] * 100))
            i_slug = int(round(cand["intensity_scale"] * 100))
            bm_slug = int(round(cand["bures_mix"] * 100))
            tagged = _make_tagged_text(axis, text_by_axis[axis], cand["intensity_scale"])
            wav_path = sweep_dir / f"{axis}_t{t_slug:02d}_a{a_slug:03d}_i{i_slug:03d}_bm{bm_slug:03d}.wav"
            jobs.append(
                {
                    "out_wav": str(wav_path),
                    "tagged_text": tagged,
                    "steer_mode": "bures",
                    "hybrid_mode": "dual-hybrid",
                    "hybrid_alpha": round(GOLDEN_HYBRID_ALPHA * cand["hybrid_alpha_scale"], 4),
                    "bures_mix": cand["bures_mix"],
                    "master_profile": master_profile,
                    "temp": cand["temp"],
                    "rng": GOLDEN_RNG,
                }
            )
            meta.append((axis, ci, cand, wav_path))

    jobs_path = sweep_dir / "jobs.jsonl"
    jobs_path.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")

    # Ensure no pre-existing tuning.json biases the sweep
    existing_tuning = work_root / "profiles" / profile_slug / "tuning.json"
    if existing_tuning.is_file():
        existing_tuning.unlink()

    cmd = [
        str(engine_exe),
        "speak-batch",
        str(jobs_path),
        "--profile",
        profile_slug,
        "--tts-model",
        tts_model,
        "--quant",
        "f32",
    ]
    print(f"  Rendering {len(jobs)} dual-hybrid candidate clips ({tts_model}, $0.00 local)...")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_root), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"100m-v2 tune speak-batch failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    print(f"  Rendered {len(jobs)} clips in {time.perf_counter() - t0:.1f}s. Scoring with ECAPA + UTMOS...")

    t_sc = time.perf_counter()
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
                "effective_alpha": round(GOLDEN_HYBRID_ALPHA * cand["hybrid_alpha_scale"], 4),
                "ecapa_cos_sim": round(float(obj.get("ecapa_cos_sim", 0.0)), 4),
                "utmos_score": round(float(obj.get("utmos_score", 0.0)), 4),
                "lufs_i": round(float(dsp.lufs_i), 2),
                "true_peak_dbtp": round(float(dsp.true_peak_dbtp), 2),
                "duration_s": round(float(dsp.duration_s), 2),
                "mcd_db": round(float(ac.mcd_db), 2),
                "f0_median_hz": round(float(ac.f0_median_hz), 1),
            }
        )
    print(f"  Scored {len(meta)} clips in {time.perf_counter() - t_sc:.1f}s.")

    _annotate_prosody_relative_to_neutral(scored)
    chosen, solver_info = _solve_cpsat_100m(scored)

    tuning_payload: dict[str, Any] = {
        "_comment": (
            f"CP-SAT dual-hybrid tuned ({solver_info['status']}, {solver_info['solve_ms']} ms) "
            f"on {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        ),
    }
    for axis, _ in EMOTION_TEXTS:
        c = chosen[axis]
        tuning_payload[axis] = {
            "intensity_scale": c["intensity_scale"],
            "hybrid_alpha_scale": c["hybrid_alpha_scale"],
            "bures_mix": c["bures_mix"],
            "temp": c["temp"],
        }

    tuning_out.parent.mkdir(parents=True, exist_ok=True)
    tuning_out.write_text(json.dumps(tuning_payload, indent=2) + "\n", encoding="utf-8")
    mean_u = float(np.mean([chosen[a]["utmos_score"] for a, _ in EMOTION_TEXTS]))
    mean_e = float(np.mean([chosen[a]["ecapa_cos_sim"] for a, _ in EMOTION_TEXTS]))
    print(
        f"  PASS [100m-v2 CP-SAT]: UTMOS={mean_u:.3f} ECAPA_raw={mean_e:.4f} "
        f"LUFS_spread={solver_info['achieved_lufs_spread']:.2f} LU -> {tuning_out.name}"
    )
    return tuning_out


def _solve_cpsat_18m(
    agg_rows: list[dict[str, Any]],
    max_lufs_spread: float = 1.5,
    max_tp_dbtp: float = -1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    spread_schedule = [max_lufs_spread, max_lufs_spread + 0.5, max_lufs_spread + 1.0, 4.0, 10.0]
    for spread_limit in spread_schedule:
        model = cp_model.CpModel()
        xs = [model.NewBoolVar(f"t_{i}") for i in range(len(agg_rows))]
        model.Add(sum(xs) == 1)

        safe_indices = {i for i, r in enumerate(agg_rows) if r["max_tp_dbtp"] <= max_tp_dbtp}
        if not safe_indices:
            safe_indices = set(range(len(agg_rows)))
        spread_ok = {i for i in safe_indices if float(agg_rows[i]["lufs_spread"]) <= spread_limit}
        if not spread_ok:
            continue
        for i in range(len(agg_rows)):
            if i not in spread_ok:
                model.Add(xs[i] == 0)

        obj_terms = []
        for i, r in enumerate(agg_rows):
            score = (
                1200.0 * r["mean_utmos"]
                + 2500.0 * r["mean_ecapa"]
                - 120.0 * r["lufs_spread"]
                - 40.0 * r["mean_mcd_db"]
            )
            obj_terms.append(int(round(score)) * xs[i])
        model.Maximize(sum(obj_terms))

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
    raise RuntimeError("CP-SAT 18m-refl solver failed to find a feasible temperature.")


def run_tune_18m(
    engine_exe: Path,
    work_root: Path,
    profile_slug: str,
    ref_wav: Path,
    tuning_out: Path,
    scorer: LocalVoiceScorer,
    master_profile: str = GOLDEN_MASTER_PROFILE,
) -> Path:
    """Run one-load 32-clip CP-SAT tuning for 18m-refl lite fallback and write `tuning_18m.json`."""
    sweep_dir = work_root / "temp" / f"tune_18m_{profile_slug}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    meta: list[tuple[float, str, Path]] = []
    for temp in CANDIDATE_TEMPS_18M:
        t_slug = int(round(temp * 100))
        for probe_id, sentence in NEUTRAL_PROBES_18M:
            wav_path = sweep_dir / f"t{t_slug:02d}_{probe_id}.wav"
            jobs.append(
                {
                    "out_wav": str(wav_path),
                    "tagged_text": f"[<neutral 50%> {sentence}]",
                    "steer_mode": "bures",
                    "hybrid_mode": "seed-only",
                    "master_profile": master_profile,
                    "temp": temp,
                    "rng": GOLDEN_RNG,
                }
            )
            meta.append((temp, probe_id, wav_path))

    jobs_path = sweep_dir / "jobs.jsonl"
    jobs_path.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")

    # Temporarily hide 100m tuning.json if present so 18m sweep uses explicit candidate temps
    tuning_100m = work_root / "profiles" / profile_slug / "tuning.json"
    backup = work_root / "profiles" / profile_slug / "tuning.json.bak_18m"
    moved = False
    if tuning_100m.is_file():
        tuning_100m.replace(backup)
        moved = True

    try:
        cmd = [
            str(engine_exe),
            "speak-batch",
            str(jobs_path),
            "--profile",
            profile_slug,
            "--tts-model",
            "18m-refl",
            "--quant",
            "f32",
        ]
        print(f"  Rendering {len(jobs)} candidate clips (18m-refl lite, $0.00 local)...")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(work_root), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"18m-refl tune speak-batch failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        print(f"  Rendered {len(jobs)} clips in {time.perf_counter() - t0:.1f}s. Scoring...")
    finally:
        if moved and backup.is_file():
            backup.replace(tuning_100m)

    by_temp: dict[float, list[dict[str, Any]]] = {t: [] for t in CANDIDATE_TEMPS_18M}
    for temp, probe_id, wav_path in meta:
        dsp = compute_dsp_telemetry(wav_path, f"t{int(round(temp * 100))}_{probe_id}")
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
                "mean_ecapa": round(float(np.mean([r["ecapa_cos_sim"] for r in rows])), 4),
                "mean_utmos": round(float(np.mean([r["utmos_score"] for r in rows])), 4),
                "mean_lufs": round(float(np.mean(lufs_vals)), 2),
                "lufs_spread": round(float(max(lufs_vals) - min(lufs_vals)), 2),
                "max_tp_dbtp": round(float(max(r["true_peak_dbtp"] for r in rows)), 2),
                "mean_mcd_db": round(float(np.mean([r["mcd_db"] for r in rows])), 2),
            }
        )

    chosen, solver_info = _solve_cpsat_18m(agg_rows)
    payload = {
        "schema_version": 1,
        "profile": profile_slug,
        "model": "18m-refl",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "solver": solver_info,
        "recommended": {
            "temp": chosen["temp"],
            "noise_clamp": 0.0,
            "rng_norm_cap": 7.2,
            "eos_threshold": -4.0,
            "master_profile": master_profile,
        },
        "candidates": agg_rows,
    }
    tuning_out.parent.mkdir(parents=True, exist_ok=True)
    tuning_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"  PASS [18m-refl CP-SAT]: temp={chosen['temp']:.2f} UTMOS={chosen['mean_utmos']:.3f} "
        f"ECAPA={chosen['mean_ecapa']:.4f} -> {tuning_out.name}"
    )
    return tuning_out
