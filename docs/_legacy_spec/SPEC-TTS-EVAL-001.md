# Multimodal TTS Evaluation, Tournament & Human-Gated Tuning Pipeline Formal Specification

| Field | Value |
| :--- | :--- |
| Document ID | `SPEC-TTS-EVAL-001` |
| Version | `0.5.0` |
| Status | `DRAFT` (remote API surface `/v1beta/` Beta) |
| Effective Date | `2026-12-20` |
| Target Audience | `humiditron` (C/C++ designer; no prior AI/ML, Python, or Rust assumed) |
| Applicability | `emotion-mlp-lab v0.2.0` (5 models × 4 steering stacks × 11 atomic emotions × RNG matrix) |
| Related Specs | `SPEC-META-001`, `SPEC-TTS-MLP-001`, `SPEC-TTS-HYBRID-001`, `SPEC-DSP-ORCH-001` |

> **Preface & Design Philosophy:** The existing synthesis stack already produces clean, intelligible speech; the goal of this pipeline is to identify which single `(model, workflow, safetensors)` configuration sounds best, and then tune that single winner to sound even better. Measure sample-level audio physics locally in Python or Rust, ask the Gemini Decisions API only perceptual questions that require listening, evaluate each emotion as an isolated atomic clip rather than a stitched composite, and gate every tuning cycle behind explicit human approval so token spend and config edits never run unattended.

## Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `0.1.0` | `2026-12-19` | Gemini / `humiditron` | Initial 2-stage Decisions API evaluation blueprint paired with local 24 kHz DSP telemetry. |
| `0.2.0` | `2026-12-19` | Gemini / `humiditron` | Added 5-model matrix (`100m`, `100m-v2`, `100m-rl`, `18m-base`, `18m-refl`), RNG ablation matrix (`pcg32` vs. `legacy`), 4-way steering/hybrid matrix, and `--hook-layer` bounds. |
| `0.3.0` | `2026-12-19` | Gemini / `humiditron` | Removed Stage 1 target leakage (blind emotion/intensity grading), added `expected_text` ground truth, added local `hf_lf_ratio_db` (`> 5 kHz`) and `lead_in_breath_db` breath/hiss detectors, mandated swapped-order `(A, B)`/`(B, A)` Stage 2 A/B, replaced stitched composites with atomic per-emotion clips, added 3-round elimination tournament converging on 1 Champion safetensors set, added 5-cycle human-gated per-axis auto-tune loop, and recorded verified `4.5K RPM / 3M TPM / 150K RPD` tier quotas. |
| `0.4.0` | `2026-12-20` | Gemini / `humiditron` | Switched synthesis driver to one-load `speak-batch` JSONL with shared primed KV cache and per-job `BATCH_JOB` timing; added `--quant f32|q80`, `--master-profile raw-clone`, and `--temp`; replaced RMS LUFS proxy with genuine ITU-R BS.1770-4 gated K-weighted LUFS; added local `numpy`/`scipy` MFCC cosine, MCD, and median F0 telemetry; added 5 paired multi-emotion blend prompts and 4 hard-text WER stress prompts; added pure-Python normalized Levenshtein WER and opt-in `--objective-metrics` (`ecapa`, `wavlm`, `utmos`, `asr`, failing loudly if missing); aligned paths to `profiles/<profile>/eval/` and `profiles/<profile>/tuning.json`. |
| `0.5.0` | `2026-12-20` | Gemini / `humiditron` | Added `--local-only` `$0.00` offline evaluation mode (`profiles/<profile>/eval/local_eval_report.json`) with cached ECAPA-TDNN (`LocalStrategy.COPY`) + UTMOS scoring; promoted `raw-clone` as golden playback mastering default; documented the offline Google OR-Tools CP-SAT 3D voice tuner (`scripts/tune_voice.py`) with voice-relative pitch (`[-2.5, +2.0] st`) and speaking-pace (`[0.85x, 1.25x]`) boundary conditions and `--resolve-only`; synced P0 RNG defaults (`noise_clamp = 0.0`, `rng_norm_cap = 7.2`) and removed stale `<profile>_tuning.json` / `audition_all_emotions.ps1` references. |

## 1. Plain-Language Summary & Scope

This specification defines an automated evaluation, tournament selection, and tuning pipeline for `emotion-mlp-lab`. It supports both a `$0.00` fully offline local evaluation & optimization path (`--local-only` in `eval/eval_tournament.py` plus the Google OR-Tools CP-SAT tuner in `scripts/tune_voice.py`) and an optional cloud perceptual tournament powered by Google's Gemini Decisions API (`gemini-decision-2`), which evaluates multiple typed yes/no (`noul`), multiple-choice (`choice`), and rubric (`score`) predicates over a single shared audio buffer in one pass (~120–170 ms) with zero output tokens (`$0.10 / 1M` input tokens).

Every emotion is synthesized and judged as an **atomic single-emotion WAV** (typically 3.0–5.0 s) rather than a stitched multi-emotion composite, preventing cross-emotion smear and enabling per-axis tuning. A 3-round elimination tournament compares any valid combination of model checkpoint (`100m`, `100m-v2`, `100m-rl`, `18m-base`, `18m-refl`), steering/hybrid stack (`mlp+seed-only`, `mlp+dual-hybrid`, `bures+dual-hybrid`, `bures+seed-only`), hook layer, and RNG configuration, converging on **one single Champion safetensors set** for the voice skin. Once the Champion is selected, per-axis knobs in `profiles/<profile>/tuning.json` are refined either offline via the CP-SAT 3D optimizer (`scripts/tune_voice.py`) or interactively via the human-gated Decisions API tuning loop (hard-capped at `5` cycles).

## 2. Principles, Assumptions & Non-Goals

### Core Assumptions

- **Audio Clock & Reference:** All evaluated WAVs SHALL be mono linear PCM at `24,000 Hz`. Reference `clean` anchors SHALL be conditioned via `PRE_EXTRACT` (`-19.0 LUFS`, `-3.0 dBTP`, `0.0 %` THD).
- **Atomic Clip Granularity:** Stage 1 and Stage 2 MUST operate on single-emotion WAV files (`1` emotion per WAV, `11` canonical axes × `1` or `3` intensity buckets). Stitched multi-emotion composite WAVs MUST NOT be passed to the Decisions API.
- **Paired-Seed Determinism:** Cross-RNG or cross-parameter A/B comparisons MUST hold `--seed` identical (`42` default). Multi-seed stability checks MUST evaluate `>= 3` distinct seeds.
- **SDK, Endpoint & Quota:** Local `.venv` carries `google-genai >= 3.2` targeting `api_version = "v1beta"` synchronously (no Batch API, no context caching). Verified active tier limits for `gemini-decision-2`: `4,500 RPM`, `3,000,000 TPM`, `150,000 RPD`. Passing `--local-only` bypasses the Decisions API completely (`$0.00`, zero API key required) and writes `profiles/<profile>/eval/local_eval_report.json`.
- **Staging & Key Hygiene:** The evaluation runner lives in `eval/eval_tournament.py` and stages all atomic, blend, and hard-text WAVs, manifests, and tuning cycle backups inside `profiles/<profile>/eval/`. Active per-emotion tuning knobs live at `profiles/<profile>/tuning.json`. When cloud evaluation is enabled, the runner MUST load its API key exclusively from `eval/gemini_api_key.txt` (or `--api-key-file`) and MUST NOT read `GEMINI_API_KEY` or `GOOGLE_API_KEY` from the process environment. `eval/gemini_api_key.txt` MUST remain gitignored and never be logged.
- **Batch Execution & Objective Metrics:** Round 1 (`11` atomic + `5` optional paired-blend clips), `--local-only` evaluation (`scripts/eval_local_<profile>.ps1`), Stage 3 tuning slots, and Final Winner Eval (`11` atomic + `5` blend + `4` hard-text clips) invoke `emotion-mlp-lab.exe speak-batch` once per candidate/slot/master, reusing one model load and primed KV cache (`--quant f32` default offline, `--master-profile raw-clone` golden default). Stage 0 computes genuine ITU-R BS.1770-4 gated K-weighted LUFS plus local MFCC cosine similarity, MCD (dB), and median F0 (Hz). Optional neural gates (`--objective-metrics ecapa,wavlm,utmos,asr`) validate installed Python packages upfront (using `LocalStrategy.COPY` on Windows for SpeechBrain ECAPA-TDNN and caching reference speaker embeddings per run) and halt with an explicit `pip install` message if unavailable.

### C/C++ Mental Model

- Treat `client.decisions.create(input=..., questions=...)` as a stateless, read-only predicate engine: `input` is a `const void *` shared buffer (JSON telemetry + WAV bytes) billed once, and `questions` is a map of isolated callbacks with zero cross-question attention.
- Because the model never sees dictionary keys, every question's full prompt MUST live inside `instructions`.
- Every answer returns a fixed struct (`{float p, float confidence}` for `noul`; `{str choice, dict probs, float confidence}` for `choice`; `{float score, dict probs, float confidence}` for `score`), so downstream tournament and tuning logic is plain deterministic `if`/`else` math.

### `OUT-OF-SCOPE`

- **Final Creative Mastering:** Automated scoring MUST NOT replace human ears for `7.5–12.0 kHz` air-shelf polish or subjective artistic preference.
- **Remote Intersample Peak Detection:** Remote audio ingestion resamples audio and MUST NOT substitute for local 4× oversampled true-peak (`dBTP`) measurement.
- **Unattended Config or Weight Mutation:** The Decisions API pipeline MUST NOT auto-loop tuning cycles without interactive approval, and MUST NOT silently overwrite `profiles/<profile>/anchors.json`, `profiles/<profile>/tuning.json`, or `.safetensors` files.

## 3. System / Signal / Data-Flow Architecture

```text
  [11 Atomic Emotion Prompts] + [Candidate Matrix: 5 Models x 4 Stacks x RNG/Hook]
                                        |
                                        v
  +----------------------------------------------------------------------------+
  | ROUND 1 / STAGE 0: Local 24 kHz DSP Physics & Breath Filter ($0.00 / clip) |
  |   - Exact PCM decode -> LUFS, 4x dBTP, clip_fraction, silence_ratio        |
  |   - Transients: crest_jump_db, transient_spike_count, zcr_anomaly          |
  |   - Breath/Hiss: hf_lf_ratio_db (>5 kHz / 80-5k Hz), lead_in_breath_db     |
  |   - Throughput: wall_to_audio_rtf = wall_s / audio_s (lower = faster)      |
  |   -> Hard-fail physics violations eliminated before any API call           |
  +----------------------------------------------------------------------------+
                                        |
                                        v
  +----------------------------------------------------------------------------+
  | ROUND 2 / STAGE 1: Blind Single-Clip Rubric (gemini-decision-2, 12 Qs)     |
  |   - Input: 1 atomic WAV + expected_text + DspTelemetry + ModelMeta + Rng   |
  |   - BLIND emotion_match (11 + other) & intensity_level (0..2) -- NO LEAK!  |
  |   - Perceptual QA: diction, breath_hiss, shrill, rush, stall, WER, 4x RNG  |
  |   -> Python grades choice == target_emotion -> TournamentScore -> Top K=4  |
  +----------------------------------------------------------------------------+
                                        |
                                        v
  +----------------------------------------------------------------------------+
  | ROUND 3 / STAGE 2: Swapped-Order A/B Finals (Top K=4, 5 Qs x 2 orders)     |
  |   - Runs BOTH (Clip A, Clip B) and (Clip B, Clip A) per emotion axis       |
  |   - Position flips collapse to tie_unclear (eliminates order bias)         |
  |   -> Crowns 1 SINGLE CHAMPION safetensors skin set                         |
  +----------------------------------------------------------------------------+
                                        |
                                        v
  +----------------------------------------------------------------------------+
  | STAGE 3: Human-Gated Cyclic Auto-Tune Loop (Champion Only, Max 5 Cycles)   |
  |   1. Prompt: "Start auto-tune on Champion? [y/N]"                          |
  |   2. Freeze passing axes; perturb tuning.json ONLY on weak axes            |
  |   3. Re-synthesize weak atomic WAVs -> Stage 0 + Stage 1 + A/B vs prev     |
  |   4. Backup profiles/<p>/tuning.cycle_N.bak.json; display per-axis delta   |
  |   5. Gate: "[t] Keep tuning / [a] Accept / [r] Roll back / [d] Done"       |
  +----------------------------------------------------------------------------+
```

## 4. Stage-by-Stage Component Specifications

### Stage 0 — Local Objective DSP & Breath/Hiss Telemetry

Decodes each atomic mono `24,000 Hz` WAV into normalized `float32` PCM (`[-1.0, 1.0]`) and computes exact physics metrics before any network I/O.

- `dur_ratio = dur_cand_s / max(dur_ref_s, 1e-6)`
- `wall_to_audio_rtf = wall_synth_s / max(dur_cand_s, 1e-6)` (strictly `< 1.0` means faster than real-time; lower is faster)
- `crest_jump_db = max_win(20 * log10(peak_w / max(rms_w, 1e-9))) - global_crest_db`
- `zcr_anomaly = max_win(|zcr_w - median_zcr|) / max(iqr_zcr, 1e-6)`
- `hf_lf_ratio_db = 10 * log10(E_fft(5000..12000 Hz) / max(E_fft(80..5000 Hz), 1e-12))` (directly separates clean studio floor near `-27.0 dB` from breathy/hissy Bures anchors near `-21.7 dB`)
- `lead_in_breath_db = 20 * log10(rms(first 300 ms non-speech lead-in) + 1e-12)`

**Stage Invariant:** Every scalar MUST satisfy `math.isfinite`. Non-finite scalars, `sample_rate_hz != 24000`, `duration_s <= 0.0 s`, or `transient_spike_count < 0` MUST raise `SpecValidationError` immediately.

### Stage 1 — Blind Atomic Single-Clip Rubric (12 Parallel Questions)

Sends one atomic WAV (inline base64 `<= 15 MiB`) plus a JSON block containing `expected_text`, `dsp`, `model_meta`, and `rng_config` to `gemini-decision-2`.

- **Anti-Leakage Invariant:** `emotion_match` and `intensity_level` `instructions` MUST NOT contain `target_emotion` or `target_intensity`. Ground-truth matching (`pred == target_emotion` and `abs(score - target_idx)`) MUST occur locally in Python after the API responds.
- **Questions (12 total):**
  1. `emotion_match` (`choice`, 11 canonical axes + `other`): blind classification of primary vocal emotion.
  2. `intensity_level` (`score`, `0..2`): blind intensity rating (`0` restrained, `1` balanced, `2` pronounced).
  3. `diction_clarity` (`score`, `0..3`): spoken articulation (`0` unintelligible to `3` crisp).
  4. `breath_hiss` (`noul`): audible sighing, sharp inhales/exhales, or whispery high-frequency hiss.
  5. `shrill_pitch_spike` (`noul`): unnatural metallic or shrill pitch jumps.
  6. `pacing_rush` (`noul`): rushed or compressed phrasing relative to `dsp.dur_ratio`.
  7. `stall_loop_dropout` (`noul`): audio stall, word loop, or silence dropout.
  8. `hard_text_wer_risk` (`noul`): skipped, merged, or mispronounced words compared against `expected_text`.
  9. `rng_crackle_pop` (`noul`): clicks, crackles, or pops (cross-checked against `dsp.transient_spike_count`).
  10. `rng_timbre_jump` (`noul`): abrupt mid-clip speaker identity or tonal shift.
  11. `rng_hallucination_extra_words` (`noul`): spurious words or unprompted syllables not in `expected_text`.
  12. `eou_trailing_noise` (`score`, `0..2`): end-of-utterance stop cleanliness (`0` clean stop, `2` trailing hiss/stall).

### Stage 2 — Swapped-Order Paired A/B Adjudication (5 Parallel Questions × 2 Orders)

Compares two atomic clips of the **same emotion axis and `expected_text`** (e.g., Candidate A vs. Candidate B, or Tuning Cycle `N` vs. Cycle `N-1`).

- **Position-Bias Mitigation:** Every A/B comparison MUST run two symmetric calls: Forward `(clip_a = X, clip_b = Y)` and Reverse `(clip_a = Y, clip_b = X)`.
- **Consensus Rule:** Candidate `X` wins a question (`preferred_clip`, `intelligibility_winner`, `artifact_winner`) ONLY if Forward selects `clip_a` AND Reverse selects `clip_b`. Any order flip collapses deterministically to `tie_unclear`.
- **Questions (5 total):** `speaker_identity_match` (`noul`), `preferred_clip` (`choice`: `clip_a`, `clip_b`, `tie_unclear`), `emotion_delta` (`score`, `0..4`), `intelligibility_winner` (`choice`), `artifact_winner` (`choice`).

### Tournament Bracket — Converging to One Champion Safetensors Set

Any valid `(tts_model, steer_stack, hook_layer, rng_cfg)` entry may enter the bracket.

1. **Round 1 (Physics Filter):** Eliminate any candidate with `clip_fraction > 0.001`, `true_peak_dbtp > -1.0 dBTP`, `dur_ratio` outside `[0.65, 1.45]`, or median `hf_lf_ratio_db > -20.0 dB`.
2. **Round 2 (Blind 11-Axis Seeding):** Run Stage 1 across all 11 atomic emotion clips per surviving candidate. Compute `axis_score` in `[0.0, 1.0]` per emotion:
   - `axis_score = 0.30 * p_target_emotion + 0.20 * (diction_clarity / 3.0) + 0.15 * (1.0 - breath_hiss) + 0.15 * (1.0 - hard_text_wer_risk) + 0.10 * (1.0 - max(rng_crackle_pop, rng_timbre_jump, rng_hallucination_extra_words, stall_loop_dropout)) + 0.10 * (1.0 - eou_trailing_noise / 2.0)`
   - Rank candidates by mean `axis_score` across all 11 axes (`tournament_score`) and advance the top `K = 4` finalists (all ties at rank 4 advance).
3. **Round 3 (Swapped-Order Finals):** Run Stage 2 swapped-order A/B round-robin across the `K = 4` finalists on all 11 atomic axes. Award `1.0` point per consensus win and `0.5` per `tie_unclear`.
4. **Champion Output:** Emit one canonical `eval/champion_manifest.json` naming the single winning safetensors skin set:
   - `<profile>_<model>.safetensors` (base voice skin)
   - `<profile>_mlp_<model>.safetensors` (Head A, when MLP stack wins)
   - `<profile>_hybrid_<model>.safetensors` (Head B, when Dual-Hybrid stack wins)
   - Active `profiles/<profile>/anchors.json` and `profiles/<profile>/tuning.json`

### Stage 3A — Human-Gated Cyclic Auto-Tune Loop (`MAX_TUNE_CYCLES = 5`)

Operates strictly on the single Tournament Champion to push weak axes higher without disturbing already-strong axes.

1. **Axis Freezing:** Any emotion axis with `axis_score >= AXIS_PASS_TARGET` (`0.82`) and `breath_hiss < 0.25` is marked `FROZEN` and skipped in subsequent synthesis/API calls.
2. **Bounded Coordinate Proposal:** For each `ACTIVE` (non-frozen) axis, propose a bounded perturbation to `profiles/<profile>/tuning.json`:
   - If blind `emotion_match != target_emotion` and `breath_hiss < 0.25`: step `intensity_scale` by `+0.15` (cap `2.00`) and `hybrid_alpha_scale` by `+0.15` (cap `2.00`).
   - If `breath_hiss >= 0.35` or `hf_lf_ratio_db > -23.0 dB`: step `intensity_scale` by `-0.10` (floor `0.10`) and `temp` by `-0.05` (floor `0.30`).
   - If `hard_text_wer_risk >= 0.30` or `eou_trailing_noise >= 1.0`: step `temp` by `-0.05` (floor `0.30`) and `hybrid_alpha_scale` by `-0.10` (floor `0.00`).
3. **Verify Against Previous Cycle:** Re-synthesize ONLY active axes with the same `seed`, run Stage 0 + Stage 1 + Stage 2 swapped A/B against the previous cycle's WAV, and accept an axis update ONLY if `new_axis_score >= old_axis_score + MIN_TUNE_DELTA` (`0.02`) and Stage 2 does not lose.
4. **Atomic Backup & Interactive Human Gate:** Before writing `profiles/<profile>/tuning.json`, copy the prior file to `profiles/<profile>/tuning.cycle_{n}.bak.json`. Print the compact per-axis diff table and halt at an interactive prompt:
   - `[t] Keep tuning (next cycle, up to 5 max)`
   - `[a] Accept current tuning and finish`
   - `[r] Roll back last cycle from .bak.json and finish`
   - `[d] Done (exit without further API calls)`
5. **Hard Stop Conditions:** The loop MUST terminate automatically when `cycle == MAX_TUNE_CYCLES` (`5`), when all `11` axes are `FROZEN`, or when `max_axis_delta < MIN_TUNE_DELTA` (`0.02`).

### Stage 3B — Offline CP-SAT 3D Voice Tuner (`scripts/tune_voice.py`, `$0.00`)

For zero-cost deterministic optimization without cloud API calls, `scripts/tune_voice.py` (invoked via zero-flag `scripts/tune_<profile>.ps1`) executes a single-load `speak-batch` 3D sweep (`183` clips total: `3` neutral `temp` points + `10` emotions × `3` `temp` × `3` `hybrid_alpha_scale` × `2` `intensity_scale` points) and scores every candidate locally with ECAPA-TDNN speaker similarity, UTMOS naturalness, ITU-R BS.1770-4 LUFS/true-peak, median F0 pitch deviation (`st` relative to the voice's own neutral anchor), and speaking pace (`ms/word` ratio relative to neutral).

- **Voice-Relative Boundary Conditions:** A Google OR-Tools CP-SAT integer solver selects the jointly optimal per-emotion `(temp, hybrid_alpha_scale, intensity_scale)` tuple maximizing weighted `ECAPA + UTMOS` while minimizing cross-emotion LUFS spread and enforcing hard voice-relative pitch (`[-2.5, +2.0] st`) and speaking-pace (`[0.85x, 1.25x]`) envelopes (relaxing smoothly only on axes where no candidate sits inside the strict box).
- **Fast Re-Solve & Hygiene:** Full sweep metrics persist to `profiles/<profile>/eval/tune_report.json`, enabling `--resolve-only` (~30 ms) to tighten or adjust pitch/pace bounds without re-synthesizing audio. Temporary sweep WAVs under `temp/tune_<profile>/` are auto-cleaned on exit (`--keep-wavs` preserves them for inspection).

## 5. Parameter, Tolerance & Ratings Table

| Parameter (Symbol) | Nominal | Min–Max (Unit) | Risk if Exceeded |
| :--- | :--- | :--- | :--- |
| Sample rate (`SAMPLE_RATE_HZ`) | `24,000` | `24,000 ± 0 Hz` | FFT bin & pitch drift |
| Ref. loudness (`REF_LUFS_I`) | `-19.0` | `-20.0 to -18.0 LUFS` | Paired loudness bias |
| Ref. true peak (`REF_TRUE_PEAK_DBTP`) | `-3.0` | `-6.0 to -1.0 dBTP` | Intersample clipping |
| Atomic clip duration (`ATOMIC_CLIP_DUR_S`) | `4.0` | `1.5 to 12.0 s` | Cross-emotion smear or context starvation |
| Inline audio cap (`MAX_INLINE_AUDIO_BYTES`) | `0.2` | `0.001 to 15.0 MiB` | Request rejection / use Files API |
| Questions per call (`MAX_QUESTIONS`) | `12` | `1 to 1,000 count` | HTTP 400 above `1,000` |
| Audio token rate (`AUDIO_TOKENS_PER_SEC`) | `32` | `32 tok/s` (fixed) | Budget miscalculation |
| Input price (`INPUT_USD_PER_1M_TOK`) | `$0.10` | `$0.10 / 1M` (`$0` out) | Cost variance |
| Decision 2 RTT (`D2_RTT_MS`) | `145` | `120 to 170 ms` | Tail timeout |
| Active API Quota | `4,500` RPM | `3M` TPM / `150K` RPD | HTTP 429 throttle |
| HF/LF breath ratio (`HF_LF_MAX_DB`) | `-26.5` | `-32.0 to -20.0 dB` | Audible sigh/whisper hiss |
| Duration ratio (`DUR_RATIO_MIN..MAX`) | `1.00` | `0.65 to 1.45 ratio` | Rush or stall distortion |
| Spike delta (`SPIKE_DELTA_MAX`) | `0.45` | `0.25 to 0.70 norm` | Missed click/pop |
| Hook layer `100m*` / `18m*` | `3` / `4` | `2–4` / `3–5 idx` | Layer OOB / prosody collapse |
| Noise clamp (`NOISE_CLAMP_SIGMA`) | `0.0` (off) | `0.0` (off) or `1.5–4.0 sigma` | Non-zero re-introduces hypercube corner bias |
| Spherical norm cap (`RNG_NORM_CAP_L2`) | `7.2` | `0.0` (off) or `6.0–9.0 L2` | Off-manifold draw or over-damping |
| CP-SAT pitch bound (`PITCH_DEV_ST`) | `0.0` vs neutral | `-2.5 to +2.0 st` | Squeaky/shrill spike or unnatural bass drop |
| CP-SAT pace bound (`PACE_RATIO`) | `1.00` vs neutral | `0.85 to 1.25 x` (`ms/word`) | Rushed delivery (`< 0.85x`) or sluggish drag (`> 1.25x`) |
| Confidence gate (`CONF_GATE_MIN`) | `0.70` | `0.55 to 0.90 prob` | Unreviewed low-confidence call |
| Tournament finalists (`TOURNAMENT_TOP_K`) | `4` | `2 to 6 count` | Quadratic A/B cost growth |
| Axis freeze target (`AXIS_PASS_TARGET`) | `0.82` | `0.70 to 0.92 score` | Over-tuning already-good axes |
| Max tune cycles (`MAX_TUNE_CYCLES`) | `5` | `1 to 5 cycles` | Runaway API/synth spend |
| Min tune delta (`MIN_TUNE_DELTA`) | `0.02` | `0.01 to 0.05 score` | Chasing noise across cycles |
| `intensity_scale` | `1.00` | `0.10 to 2.00 x` | Flat delivery or clipped affect |
| `hybrid_alpha_scale` | `1.00` | `0.00 to 2.00 x` | EOS stall or shrill pitch |
| `temp` (sampling) | `0.45` | `0.30 to 0.70` tuned (`0.30 to 1.00` hard) | Slurring or monotone output |

## 6. Reference Implementation

The live, runnable implementation matching every constant and equation in Sections 4–5 lives in `eval/eval_tournament.py`. Run `python .\eval\eval_tournament.py --self-test` for zero-cost offline verification of anti-leakage, swapped-order consensus, 24 kHz DSP breath/spike detection, and bounded tuning updates.

## 7. Operating Envelope, Design Invariants & Failure Modes

### Design Invariants (By Construction)

- **Zero Target Leakage:** Stage 1 never passes `target_emotion` or `target_intensity` inside API prompt text, preventing label anchoring on flat clips.
- **Order-Bias Cancellation:** Stage 2 swapped-order consensus collapses any position-sensitive flip to `tie_unclear`.
- **Single Champion Output:** The 3-round tournament always resolves to one canonical safetensors skin bundle (`eval/champion_manifest.json`) before tuning begins.
- **Bounded Token Spend:** Every tuning cycle is gated by an interactive human prompt and hard-capped at `MAX_TUNE_CYCLES = 5`, with passing axes (`axis_score >= 0.82`) frozen to skip redundant calls.

### Behavior Near Rated Limits (Derating Zone)

- Tight `--rng-norm-cap 6.5` (near the 32-D expected L2 norm `E[||z||] ≈ 5.66`) can damp high-energy prosody on `excited` and `angry`; Stage 1 blind `intensity_level` flags this drop automatically.
- When `hf_lf_ratio_db` sits in the `-23.0 to -20.0 dB` band (typical of breathy Bures anchors), Stage 3 automatically steps down `intensity_scale` and `temp` instead of pushing drive higher.

### Failure Modes & Fault Recovery

- **Invalid Local Audio or Telemetry:** Non-`24,000 Hz` audio, empty buffers, or non-finite DSP scalars raise `SpecValidationError` prior to any API call.
- **Inline Size Overflow (`> 15 MiB`):** Raises `SpecValidationError`; caller switches to Files API URI upload.
- **Tuning Regression:** If a cycle's proposed `profiles/<profile>/tuning.json` degrades an axis or loses swapped-order A/B, the axis change is rejected automatically, and `[r] Roll back` restores `profiles/<profile>/tuning.cycle_{n}.bak.json` in one step.

### Honest Boundary Disclosure (`TBD`)

- Exact `google-genai` HTTP 4xx/5xx exception class hierarchy on `/v1beta/decisions` under burst concurrency: `TBD` (verify on first live run).
- Calibrated `CONF_GATE_MIN` and `AXIS_PASS_TARGET` cutoffs on `sourcherry`'s 11-axis baseline: `TBD` (calibrate on first live 11-clip run).

## 8. Appendices

### Scaled Cost, Token & Latency Budgets

Assumes atomic `4.0 s` WAV clips (`128` audio tokens @ `32 tok/s`), `$0.10 / 1M` input tokens, `$0` output tokens, and `145 ms` nominal single-call RTT. Stage 1 (`12` Qs) ≈ `1,150 tok/call`; Stage 2 paired (`5` Qs, two WAVs) ≈ `1,144 tok/call` (`2,288 tok` per swapped pair).

| Workload | API Calls | Est. Input Tokens | Est. Cost (USD) |
| :--- | :---: | :---: | :---: |
| Single candidate (11 atomic emotions, Stage 1) | `11` | `12,650` | `$0.0013` |
| Round 2 Seeding (20 candidates: 5 models × 4 stacks × 11 axes) | `220` | `253,000` | `$0.0253` |
| Round 3 Swapped A/B Finals (`K = 4`, 6 pairs × 11 axes × 2 orders) | `132` | `151,008` | `$0.0151` |
| Full 5-Model Tournament (Round 2 + Round 3 -> 1 Champion) | `352` | `404,008` | `$0.0404` |
| Stage 3 Auto-Tune (5 cycles × ~5 active axes avg, S1 + swapped A/B) | `75` | `85,950` | `$0.0086` |
| **End-to-End 5-Model Tournament + 5-Cycle Human-Gated Tune** | **`427`** | **`489,958`** | **`$0.0490`** |

### Normative References

1. Google AI Studio — Gemini Decisions API Documentation (`https://aistudio.google.com/docs/decisions-api`)
2. Google AI Studio — `gemini-decision-2` Model Card (`https://aistudio.google.com/docs/models/gemini-decision-2`)
3. Google Blog — *Gemini Decision 2: A frontier decision model* (`https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/`)
4. Repository documentation: `docs/WORKBOOK.md`, `REMEDIAL.md`, `REMEDIAL.html` (`emotion-mlp-lab v0.2.0`)
