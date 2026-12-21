#!/usr/bin/env python3
"""CLI #1 (`voice-build`): Compile raw WAVs + manifest.jsonl into a Word Gremlin `voice/` folder.

End-to-end pipeline matching the verified `sourcherry` and `cybernetic` conversion method:
  1. Ingest & audit raw WAVs + `manifest.jsonl` (supports portable relative or absolute paths)
  2. Linear `pre_extract` DSP conditioning (0.0% THD, -19 LUFS, -3 dBTP, 1.00x pace default)
  3. Rust `extract` + `extract-hidden` (`100m-v2`, `f32`, 8 probes x 8 steps @ T=0.45)
  4. PyTorch Head B training (`11 -> 128 -> 1024`, Layer 3, exact zero-anchor neutrality)
  5. [Default ON] `18m-refl` lite fallback KV-cache export (`uvx pocket-tts export-voice`)
  6. [Default ON] Local `$0.00` OR-Tools CP-SAT tuning (`100m-v2` 11-axis + `18m-refl` lite)
  7. Pack & SHA-256 verify `<out>/voice/` ready to drop into a Word Gremlin skin
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voice_tools.contracts import (
    GOLDEN_LITE_LANGUAGE,
    GOLDEN_MASTER_PROFILE,
    GOLDEN_MODEL,
    GOLDEN_PACE,
    MODEL_SPECS,
    load_and_validate_manifest,
    resolve_engine_binary,
    validate_skin_id,
)
from voice_tools import dsp as dsp_mod
from voice_tools import train_head_b as head_b_mod
from voice_tools.pack import pack_voice_folder


def _run_checked(cmd: list[str], cwd: Path, label: str) -> None:
    print(f"  >> {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd))
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}: {' '.join(cmd)}")


def _pick_neutral_reference(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if row["id"] == "neutral_mid_00":
            return row
    for row in rows:
        if row["emotion"] == "neutral" and row["tier"] == "mid":
            return row
    for row in rows:
        if row["emotion"] == "neutral":
            return row
    raise ValueError("Manifest contains no 'neutral' clip for speaker reference and lite export.")


def _run_preconditioning(
    rows: list[dict[str, Any]],
    out_dir: Path,
    pace: float,
    workers: int,
) -> tuple[Path, dict[str, Path]]:
    """Run strictly linear SPEC-DSP-ORCH-001 `pre_extract` conditioning on all manifest WAVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = dsp_mod.OrchestrationProfile.PRE_EXTRACT

    def _process_one(row: dict[str, Any]) -> tuple[str, Path, str]:
        src_path = Path(row["resolved_wav_path"])
        dst_name = f"{row['id']}.wav"
        dst_path = out_dir / dst_name
        data, sr = sf.read(str(src_path), dtype="float64")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = dsp_mod._apply_pace_if_needed(data, sr, pace)
        cfg = replace(dsp_mod.route_profile(prof, sr), output_bits=24)
        seed = int.from_bytes(hashlib.blake2b(str(src_path).encode("utf-8"), digest_size=4).digest(), "little")
        out, m = dsp_mod.execute_orchestration(data, cfg, rng_seed=seed, preserve_input_sr=False)
        sf.write(str(dst_path), out, int(m["effective_fs_hz"]), subtype="PCM_24")
        summary = f"LUFS={m['lufs_post']:.2f} TP={m['true_peak_dbtp']:.2f}dBTP"
        return row["id"], dst_path, summary

    id_to_path: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(_process_one, rows))

    for rec_id, dst_path, _ in results:
        id_to_path[rec_id] = dst_path

    # Emit preconditioned manifest.jsonl with resolved paths for the Rust extractor
    manifest_out = out_dir / "manifest.jsonl"
    lines: list[str] = []
    for row in rows:
        out_row = {k: v for k, v in row.items() if k != "resolved_wav_path"}
        out_row["wav_path"] = str(id_to_path[row["id"]])
        lines.append(json.dumps(out_row, ensure_ascii=False))
    manifest_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_out, id_to_path


def _train_head_b(
    hidden_path: Path,
    out_path: Path,
    tts_model: str,
    epochs: int,
    lr: float,
) -> None:
    if not hidden_path.is_file():
        raise FileNotFoundError(f"Hidden-state dataset not found: {hidden_path}")
    profile = head_b_mod.MODEL_PROFILES[tts_model]
    hook_layer = profile.hook_layer_default
    profile.validate_hook_layer(hook_layer)

    tensors = head_b_mod.load_safetensors_numpy(hidden_path)
    sliders = tensors["emotion_vec_255"]
    hidden_all = tensors["hidden_states"]
    if hidden_all.ndim != 3 or hidden_all.shape[1] != profile.num_layers or hidden_all.shape[2] != profile.d_model:
        raise ValueError(
            f"hidden_states shape {hidden_all.shape} != expected [N, {profile.num_layers}, {profile.d_model}]"
        )
    layer_states = hidden_all[:, hook_layer, :]
    print(
        f"  Training Head B ({tts_model}) | N={sliders.shape[0]} clips | "
        f"layer={hook_layer} | d_model={profile.d_model} | epochs={epochs}"
    )
    model, metrics = head_b_mod.train_head_b(
        sliders_255=sliders,
        hidden_layer_states=layer_states,
        profile=profile,
        hook_layer=hook_layer,
        epochs=epochs,
        lr=lr,
        w_orth=head_b_mod.W_ORTH_SINGLE_SPK,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zero_err = head_b_mod.export_head_b_safetensors(model, profile, hook_layer, out_path)
    print(
        f"  PASS [Head B]: {out_path.name} ({out_path.stat().st_size / 1024.0:.1f} KB) | "
        f"base={metrics['baseline_mode']} | norm_max={metrics['norm_max']:.2f} | zero_err={zero_err:.2e}"
    )


def _export_lite_18m_voice(ref_wav: Path, out_safetensors: Path) -> Path:
    """Export 18m-refl single-emotion KV-cache voice using Pocket TTS v4.0 (`uvx pocket-tts`)."""
    uvx = shutil.which("uvx")
    ptts_cli = shutil.which("pocket-tts")
    out_safetensors.parent.mkdir(parents=True, exist_ok=True)

    # pocket-tts's built-in wave reader requires 16-bit PCM unless soundfile is installed
    # inside its isolated uvx environment; write a 16-bit PCM staging copy so it always works.
    pcm16_wav = out_safetensors.parent / f"{ref_wav.stem}_pcm16.wav"
    data, sr = sf.read(str(ref_wav), dtype="float32")
    sf.write(str(pcm16_wav), data, sr, subtype="PCM_16")

    if uvx:
        cmd = [
            uvx,
            "pocket-tts",
            "export-voice",
            "--language",
            GOLDEN_LITE_LANGUAGE,
            str(pcm16_wav),
            str(out_safetensors),
        ]
    elif ptts_cli:
        cmd = [
            ptts_cli,
            "export-voice",
            "--language",
            GOLDEN_LITE_LANGUAGE,
            str(pcm16_wav),
            str(out_safetensors),
        ]
    else:
        pcm16_wav.unlink(missing_ok=True)
        raise FileNotFoundError(
            "Lite 18m-refl export requires 'uvx' (or 'pocket-tts') on PATH.\n"
            "Install uv (`https://docs.astral.sh/uv/`), pass a pre-exported file via --lite-voice <path>, "
            "or skip the lite fallback with --no-lite."
        )

    try:
        _run_checked(cmd, cwd=out_safetensors.parent, label="18m-refl lite voice export")
    finally:
        pcm16_wav.unlink(missing_ok=True)

    if not out_safetensors.is_file():
        raise FileNotFoundError(f"Expected lite voice output missing after export: {out_safetensors}")
    return out_safetensors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-build",
        description=(
            "Ingest raw WAVs + manifest.jsonl, precondition audio, extract tensors, train Head B, "
            "tune with CP-SAT + 18m-refl lite fallback (default ON), and emit a Word Gremlin `voice/` folder."
        ),
    )
    parser.add_argument("--input", type=Path, required=True, help="Input directory containing raw WAVs (and manifest.jsonl)")
    parser.add_argument("--manifest", type=Path, default=None, help="Explicit manifest.jsonl path (default: <input>/manifest.jsonl)")
    parser.add_argument("--skin-id", type=str, required=True, help="Target Word Gremlin skin ID (e.g. sourcherry, cybernetic)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (writes <out>/voice/ ready for Word Gremlin)")
    parser.add_argument("--tts-model", type=str, default=GOLDEN_MODEL, choices=tuple(MODEL_SPECS.keys()), help=f"Primary Pocket TTS model (default: {GOLDEN_MODEL})")
    parser.add_argument("--pace", type=float, default=GOLDEN_PACE, help=f"Pre-extract pace multiplier (default: {GOLDEN_PACE:.2f})")
    parser.add_argument("--epochs", type=int, default=400, help="Head B training epochs (default: 400)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Head B AdamW learning rate (default: 3e-4)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="Parallel workers for DSP preconditioning")
    parser.add_argument("--engine-exe", type=Path, default=None, help="Explicit path to compiled emotion-mlp-lab.exe")
    parser.add_argument("--anchors-override", type=Path, default=None, help="Optional anchors.json manual bucket override file")
    parser.add_argument("--lite-voice", type=Path, default=None, help="Optional pre-exported 18m-refl KV-cache .safetensors (skips uvx export)")
    parser.add_argument("--no-tune", action="store_true", help="Disable local ($0.00) OR-Tools CP-SAT tuning (uses factory defaults)")
    parser.add_argument("--no-lite", action="store_true", help="Disable 18m-refl lite fallback voice bundling")
    parser.add_argument("--format", choices=("dir", "zip", "both"), default="dir", help="Output bundle format (default: dir -> <out>/voice/)")
    parser.add_argument("--work-dir", type=Path, default=None, help="Persistent staging directory (default: temporary directory)")
    parser.add_argument("--keep-work", action="store_true", help="Keep intermediate staging directory after completion")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest, WAVs, and toolchain without running build stages")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.perf_counter()

    skin_id = validate_skin_id(args.skin_id)
    input_dir = args.input.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    manifest_path = (args.manifest or (input_dir / "manifest.jsonl")).expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    spec = MODEL_SPECS[args.tts_model]
    model_slug = spec["model_slug"]
    pace_tag = f"{args.pace:.2f}x"
    do_tune = not args.no_tune
    do_lite = not args.no_lite

    print(f"=== [1/7] Ingest & validate manifest ({manifest_path}) ===")
    rows = load_and_validate_manifest(manifest_path, input_dir=input_dir, verify_wavs=True)
    ref_row = _pick_neutral_reference(rows)
    engine_exe = resolve_engine_binary(args.engine_exe)

    if args.lite_voice is not None and not args.lite_voice.expanduser().resolve().is_file():
        raise FileNotFoundError(f"--lite-voice file not found: {args.lite_voice}")

    print(
        f"  OK: {len(rows)} validated WAVs | skin_id={skin_id} | model={args.tts_model} | "
        f"tune={do_tune} | lite_18m={do_lite} | ref={ref_row['id']}"
    )
    print(f"  Rust engine: {engine_exe}")

    if args.dry_run:
        if do_lite and args.lite_voice is None and not (shutil.which("uvx") or shutil.which("pocket-tts")):
            print("  [WARN] 'uvx' / 'pocket-tts' not found on PATH; pass --lite-voice <path> or --no-lite when running.")
        print(f"[DRY-RUN] Validation passed. Output target: {out_dir / 'voice'}")
        return 0

    tmp_ctx = None
    if args.work_dir is not None:
        work_root = args.work_dir.expanduser().resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        cleanup_work = False
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"voice_build_{skin_id}_")
        work_root = Path(tmp_ctx.name)
        cleanup_work = not args.keep_work

    try:
        profile_dir = work_root / "profiles" / skin_id
        tensors_dir = profile_dir / "tensors"
        tensors_dir.mkdir(parents=True, exist_ok=True)

        if args.anchors_override is not None:
            src_override = args.anchors_override.expanduser().resolve()
            if not src_override.is_file():
                raise FileNotFoundError(f"--anchors-override file not found: {src_override}")
            shutil.copy2(src_override, profile_dir / "anchors.json")

        print(f"\n=== [2/7] Pre-extract DSP conditioning ({len(rows)} WAVs, pace={pace_tag}) ===")
        t2 = time.perf_counter()
        precond_dir = work_root / "preconditioned"
        precond_manifest, precond_map = _run_preconditioning(rows, precond_dir, args.pace, args.workers)
        precond_ref_wav = precond_map[ref_row["id"]]
        print(f"  PASS: Conditioned {len(rows)} WAVs in {time.perf_counter() - t2:.1f}s -> {precond_dir}")

        print(f"\n=== [3/7] Extract anchors & Flow LM hidden states ({args.tts_model}, f32) ===")
        _run_checked(
            [
                str(engine_exe),
                "extract",
                str(precond_manifest),
                "--profile",
                skin_id,
                "--tts-model",
                args.tts_model,
            ],
            cwd=work_root,
            label="Rust anchor extraction",
        )
        _run_checked(
            [
                str(engine_exe),
                "extract-hidden",
                str(precond_manifest),
                "--profile",
                skin_id,
                "--tts-model",
                args.tts_model,
                "--steps",
                "8",
                "--probes",
                "8",
                "--temp",
                "0.45",
                "--quant",
                "f32",
            ],
            cwd=work_root,
            label="Rust hidden-state extraction",
        )

        anchor_path = tensors_dir / f"{skin_id}_{model_slug}.safetensors"
        hidden_path = tensors_dir / f"{skin_id}_hidden_{model_slug}.safetensors"
        head_b_path = tensors_dir / f"{skin_id}_hybrid_{model_slug}.safetensors"

        print(f"\n=== [4/7] Train Head B ({args.tts_model}, Layer {spec['default_hook_layer']}) ===")
        _train_head_b(hidden_path, head_b_path, args.tts_model, args.epochs, args.lr)

        lite_voice_path: Path | None = None
        if do_lite:
            print("\n=== [5/7] Build 18m-refl lite fallback voice ===")
            if args.lite_voice is not None:
                lite_voice_path = args.lite_voice.expanduser().resolve()
                print(f"  Using provided --lite-voice: {lite_voice_path}")
            else:
                lite_voice_path = _export_lite_18m_voice(
                    precond_ref_wav,
                    tensors_dir / f"{skin_id}_18m_refl_single.safetensors",
                )
            if do_tune:
                _run_checked(
                    [
                        str(engine_exe),
                        "extract",
                        str(precond_manifest),
                        "--profile",
                        skin_id,
                        "--tts-model",
                        "18m-refl",
                    ],
                    cwd=work_root,
                    label="Rust 18m-refl anchor extraction (for CP-SAT lite tuning)",
                )
        else:
            print("\n=== [5/7] Skipping 18m-refl lite fallback (--no-lite) ===")

        tuning_path: Path | None = None
        tuning_18m_path: Path | None = None
        if do_tune:
            print("\n=== [6/7] Local ($0.00) OR-Tools CP-SAT voice tuning ===")
            from voice_tools.metrics import LocalVoiceScorer
            from voice_tools.tune import run_tune_100m, run_tune_18m

            scorer = LocalVoiceScorer()
            tuning_path = run_tune_100m(
                engine_exe=engine_exe,
                work_root=work_root,
                profile_slug=skin_id,
                ref_wav=precond_ref_wav,
                tuning_out=profile_dir / "tuning.json",
                scorer=scorer,
                tts_model=args.tts_model,
                master_profile=GOLDEN_MASTER_PROFILE,
            )
            if do_lite:
                tuning_18m_path = run_tune_18m(
                    engine_exe=engine_exe,
                    work_root=work_root,
                    profile_slug=skin_id,
                    ref_wav=precond_ref_wav,
                    tuning_out=profile_dir / "tuning_18m.json",
                    scorer=scorer,
                    master_profile=GOLDEN_MASTER_PROFILE,
                )
        else:
            print("\n=== [6/7] Skipping CP-SAT tuning (--no-tune; using factory defaults) ===")

        print(f"\n=== [7/7] Pack & SHA-256 verify Word Gremlin voice folder ===")
        outputs = pack_voice_folder(
            skin_id=skin_id,
            anchor_src=anchor_path,
            head_b_src=head_b_path,
            out_dir=out_dir,
            tts_model=args.tts_model,
            pace_master=pace_tag,
            tuning_path=tuning_path,
            fallback_18m_src=lite_voice_path,
            fallback_18m_tuning_path=tuning_18m_path,
            bundle_format=args.format,
        )

        print(f"\nDONE in {time.perf_counter() - t_start:.1f}s. Ready for Word Gremlin:")
        for out_path in outputs:
            print(f"  -> {out_path}")
        if not cleanup_work:
            print(f"  (staging preserved at: {work_root})")
        return 0
    finally:
        if tmp_ctx is not None and cleanup_work:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
