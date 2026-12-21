/*
######################################################
||                                                  ||
||  File:       mod.rs                              ||
||  Abstract:   Audio I/O, DSP, and anchor scoring. ||
||  Date:       12/17/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Audio subsystem facade covering resilient WAV I/O, `SPEC-DSP-VOCAL-002`
//! playback mastering DSP, and anchor candidate quality scoring.

mod dsp;
pub use self::dsp::{polish_playback_segment_with_profile, MasterProfile};

mod scoring;
pub use self::scoring::{score_anchor_candidate, trim_anchor_frames};

mod wav;
pub use self::wav::{read_wav_mono_24k_prompt, write_wav_direct};
