# 0001. Dual-Language Split Between Rust Runtime and Python Toolkit

- **Status:** Accepted
- **Date:** 2026-12-22

## Context and Problem Statement

`pocket-steer` needs both fast, deterministic Pocket TTS inference / geometric steering / live speaker playback and flexible dataset generation, model training, OR-Tools CP-SAT optimization, and manifest packaging.

## Decision

Keep inference, anchor/hidden-state extraction, `18m-refl` lite export, geometric math (`spherical`, `coral`, `bures`), DSP mastering, and live chat playback in pure Rust (`src/`, crate `emotion-mlp-lab`). Keep Gemini Batch API fetching, DSP preconditioning, Head B training, CP-SAT tuning, and SHA-256 pack assembly in Python (`voice_tools/`, package `voice-toolkit`).

Python invokes the compiled Rust binary over subprocesses with explicit timeouts; Rust has zero runtime dependency on Python.

## Consequences

- **Positive:** Fast, memory-safe Rust inference with no Python runtime inside Word Gremlin skins; direct access to PyTorch, SciPy, and OR-Tools for dataset prep and tuning.
- **Negative:** Contributors maintain two toolchains (Cargo Edition 2024 + Python 3.14) and a CLI/file contract (`manifest.jsonl`, `.safetensors`, `voice_manifest.json`) between them.
