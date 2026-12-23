# Architecture — `pocket-steer` (`emotion-mlp-lab` + `voice-toolkit`)

## Bird's-Eye Overview

`pocket-steer` is a dual-language voice engineering toolkit that turns raw emotional speech clips into SHA-256-verified Word Gremlin `voice/` packs (`.wgs` v1 compatible). Python (`voice_tools/`) handles dataset generation, DSP preconditioning, Head B training, CP-SAT tuning, and manifest packing; Rust (`src/`, crate `emotion-mlp-lab`) handles high-speed Pocket TTS inference, anchor/hidden-state extraction, geometric voice steering, live Gemini chat playback, and vocal mastering.

```text
Gemini Batch/Realtime API
        │
        ▼
  voice-fetch (Python) ──► raw WAVs + manifest.jsonl
        │
        ▼
  voice-build (Python)
   ├── dsp.py             ──► linear pre_extract DSP conditioning
   ├── emotion-mlp-lab    ──► anchor.safetensors + hidden states + 18m-refl lite export (Rust)
   ├── train_head_b.py    ──► head_b.safetensors (11 → 128 → 1024 residual steering head)
   ├── tune.py            ──► OR-Tools CP-SAT tuning for 100m-v2 & 18m-refl
   └── pack.py            ──► <out>/voice/{voice_manifest.json, *.safetensors} (SHA-256)
```

## Codemap

### Rust Runtime (`src/`, Edition 2024, crate `emotion-mlp-lab`)

- `src/main.rs` — CLI argument parsing and dispatch to subcommands (`chat`, `demo_ab`, `demo_all`, `extract`, `extract_hidden`, `speak`, `speak_batch`, `speak_raw`, `speak_tags`, `synth`).
- `src/commands/` — Command handlers:
  - `chat.rs` — Interactive Gemini chat loop with bounded `ureq::AgentBuilder` HTTP timeouts, prosody-tagged streaming, and `rodio` playback.
  - `extract.rs` — Dataset anchor and Flow LM hidden-state extraction into `.safetensors`.
  - `speak.rs` — Single, raw, tagged, batch, and demo synthesis entry points.
- `src/synth.rs` — Core Pocket TTS flow-matching synthesis loop, Mimi latent batch decoding, and multi-segment tagged dialogue rendering.
- `src/hybrid.rs` — Dual-hybrid steering runtime configuration, Layer 3 residual hook application, and envelope stepping.
- `src/mlp.rs` — Pure-Rust inference for the trained Head B emotion MLP (`11 -> 128 -> 1024`).
- `src/skin.rs` — Skin loading, in-RAM `PromptCache`, `SteerMode`, and slider mixing.
- `src/tags.rs` — Prosody tag parsing and clause-break segmentation.
- `src/assets.rs` — Asset resolution, Hugging Face Hub downloads, quantization modes, and deterministic RNG seeding.
- `src/config.rs` — Model specifications (`100m`, `18m-base`, `18m-refl`), emotion defaults, and golden runtime constants.
- `src/audio/` — DSP mastering (`dsp.rs` — `SPEC-DSP-ORCH-001` 10-slot vocal chain with bounded `OnceLock<Mutex<HashMap<...>>>` sinc-kernel and IR caches), scoring (`scoring.rs`), and WAV I/O (`wav.rs`).
- `src/math/` — Geometric steering primitives: Riemannian/spherical tangent space (`spherical.rs`), full-covariance CORAL (`coral.rs`), Gaussian Wasserstein-2 / Bures barycenters (`bures.rs`), and Jacobi symmetric eigendecomposition (`linalg.rs`).

### Python Toolkit (`voice_tools/`, Python 3.14+, package `voice-toolkit`)

- `voice_tools/fetch_cli.py` — `voice-fetch` CLI for Gemini `v1beta` Batch API (with `ActiveBatchJobState` resume persistence, bounded poll deadline, and retry filtering to transient network/HTTP 429/5xx errors) and realtime fetching.
- `voice_tools/build_cli.py` — `voice-build` orchestrator invoking DSP conditioning, Rust extraction/export subprocesses (with explicit timeouts), Head B training, CP-SAT tuning, and packing.
- `voice_tools/contracts.py` — Shared golden constants, `EMOTION_AXES`, `FACTORY_TUNING`, `MODEL_SPECS`, `SCHEMA_VERSION`, and SHA-256 helpers.
- `voice_tools/dsp.py` — `SPEC-DSP-ORCH-001` audio conditioning pipeline, `manifest.jsonl` row validation (`TypeAdapter`), optional time-stretching via `audiostretchy`, and `--self-test`.
- `voice_tools/train_head_b.py` — Head B (`11 -> 128 -> 1024`) training and `--self-test`.
- `voice_tools/metrics.py` — Local `$0.00` DSP telemetry, BS.1770 LUFS, 4x true peak, acoustic similarity (MFCC/F0), ECAPA-TDNN, and UTMOS scoring.
- `voice_tools/tune.py` — OR-Tools CP-SAT parameter optimization for `100m-v2` and `18m-refl` using canonical snake_case `CpModel` methods, plus timeout-guarded batch synthesis calls.
- `voice_tools/pack.py` — Pydantic-validated tuning override loader (`TuningOverride`, `FallbackTuningFile`), integrity hashing, and `<out>/voice/` pack assembly.

### Scripts & Configs

- `configs/` — Voice definitions, dialog prompts, and carrier sentences (`sourcherry_*`, `cybernetic_*`, `gremlin_*`, `carriers.json`).
- `build_all.ps1` / `demo_all.ps1` — Batch multi-voice build and demo synthesis PowerShell wrappers.
- `docs/_legacy_spec/` — Archived design specs retained for historical reference.

## Key Invariants & Boundaries

- **External payloads parsed at boundaries:** JSON/JSONL inputs in Python (`manifest.jsonl`, `tuning.json`, `active_batch_job.json`) are validated via Pydantic v2 (`BaseModel` / `TypeAdapter`).
- **No `unsafe` and zero panics in production Rust:** `Cargo.toml` enforces `unsafe_code = "forbid"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `todo = "deny"`, `unimplemented = "deny"`, and `wildcard_imports = "deny"`.
- **Bounded waits on external I/O:** Rust Gemini HTTP requests enforce explicit `ureq::AgentBuilder` connect (`10s`) and total (`60s`) timeouts; Python batch polling enforces `timeout_s` monotonic deadlines; Python subprocess invocations enforce explicit `timeout_s` bounds.
- **Portable manifests & integrity:** `manifest.jsonl` uses relative WAV filenames; emitted `voice_manifest.json` records SHA-256 digests for every packed `.safetensors` artifact.
- **Layer boundary:** Python never implements flow-matching TTS inference directly—it delegates extraction and `18m-refl` export to the compiled `emotion-mlp-lab` binary. Rust never depends on Python at runtime.
