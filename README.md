# Voice Toolkit (`voice-fetch` + `voice-build`)

Self-contained two-CLI toolchain for generating raw emotional voice datasets via the Google Gemini API and compiling them into SHA-256-verified `voice/` folders ready for Word Gremlin skins (`.wgs` v1).

This directory is structured as a standalone future repository root (including the Rust Pocket TTS extractor runtime in `src/` + `Cargo.toml`) so it can later be promoted to the repository root cleanly.

## Setup

1. **Build the Rust runtime**:
   ```powershell
   cargo build --release
   ```
2. **Install the two CLI entrypoints into `.venv`** (editable install):
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   .\.venv\Scripts\pip.exe install -e .
   ```
   After installation, both `voice-fetch` and `voice-build` are available directly inside `.venv\Scripts\` (or via `python -m voice_tools.fetch_cli` / `python -m voice_tools.build_cli`).

---

## CLI 1: `voice-fetch` (Google API Batch Clip Generator)

Generates raw 11-axis emotional WAV clips + a portable `manifest.jsonl` (using relative filenames) over the Gemini `v1beta` Batch API (50% off) or parallel realtime mode.

The Google voice ID can be stored in `--voice-config` (`"voice_id": "voice_..."`) **or** overridden directly via `--voice-id` on the command line.

```powershell
# Dry-run config validation and chunk count (zero API cost)
voice-fetch `
  --voice-config .\configs\sourcherry_voice.json `
  --dialog-config .\configs\sourcherry_dialog.json `
  --voice-id voice_pb8em6ny92lh `
  --out .\work\myvoice_raw `
  --per-bucket 5 `
  --dry-run

# Submit 50%-off Batch API job (persists active_batch_job.json for safe resume)
voice-fetch `
  --voice-config .\configs\sourcherry_voice.json `
  --dialog-config .\configs\sourcherry_dialog.json `
  --voice-id voice_pb8em6ny92lh `
  --key-file .\assets\gemini_api_key.txt `
  --out .\work\myvoice_raw `
  --per-bucket 5

# Resume an in-flight batch job if interrupted
voice-fetch `
  --voice-config .\configs\sourcherry_voice.json `
  --dialog-config .\configs\sourcherry_dialog.json `
  --key-file .\assets\gemini_api_key.txt `
  --out .\work\myvoice_raw `
  --resume-job "batches/YOUR_JOB_ID"
```

---

## CLI 2: `voice-build` (Audio -> Word Gremlin `voice/` Compiler)

Ingests any folder of raw WAVs + `manifest.jsonl` (from `voice-fetch` or your own recordings), runs linear `pre_extract` DSP conditioning, extracts `100m-v2` anchors and Flow LM hidden states, trains Head B (`11 -> 128 -> 1024`), exports the `18m-refl` lite fallback voice, runs local OR-Tools CP-SAT tuning for both `100m-v2` and `18m-refl`, and emits a SHA-256-verified `<out>/voice/` folder.

**Defaults:** `--tune` (CP-SAT) and `--with-lite` (`18m-refl` fallback) are **ON by default** (matching the `sourcherry` and `cybernetic` production builds). Use `--no-tune` or `--no-lite` to opt out.

```powershell
# Validate raw dataset and toolchain without running build stages
voice-build `
  --input .\assets\raw `
  --skin-id sourcherry `
  --out .\dist\sourcherry `
  --dry-run

# Full production build (precondition -> extract -> train Head B -> 18m-refl lite -> CP-SAT tune -> pack)
voice-build `
  --input .\work\myvoice_raw `
  --skin-id myvoice `
  --out .\dist\myvoice
```

### Output Layout (Word Gremlin Ready)

```text
<out>/voice/
├── voice_manifest.json          # schema_version=1, 100m-v2 + bures + dual-hybrid + CP-SAT tuning + SHA-256s
├── anchor.safetensors           # 33-anchor 100m-v2 speaker/timbre lock
├── head_b.safetensors           # Flow LM Layer 3 residual steering head
└── voice_18m_refl.safetensors   # 18m-refl lite KV-cache fallback (omitted if --no-lite)
```

Drop `<out>/voice/` directly into a Word Gremlin skin directory and pack with `word-gremlin/scripts/skin_tools/scripts/pack_wgs.py`.

---

## Batch Scripts (`build_all.ps1` & `demo_all.ps1`)

For multi-voice workflows staged under `.\assets\*_raw` (e.g. `cybernetic_raw`, `gremlin_raw`, `sourCherry_raw`):

```powershell
# Build every *_raw folder in .\assets into .\dist\<skin_id>\voice
# Automatically repairs stale wav_path entries in manifest.jsonl when local WAVs exist
.\build_all.ps1

# Optional flags: rebuild Rust runtime first, or filter to specific voices
.\build_all.ps1 -BuildRust -Only cybernetic,gremlin

# Synthesize all 11 emotes per built pack under .\dist -> .\demo_clips\<name>\<axis>.wav
.\demo_all.ps1 -NoPlay

# Filter to specific distros and play each clip back
.\demo_all.ps1 -Only cybernetic,gremlin,sourcherry
```

---

## Contributors
- **Humiditron**
- **Antigravity (Google DeepMind)**