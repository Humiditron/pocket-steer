/*
######################################################
||                                                  ||
||  File:       mod.rs                              ||
||  Abstract:   CLI subcommand implementations.     ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! CLI subcommand facade (`extract`, `chat`, `speak-tags`, `speak-batch`,
//! `speak-raw`, `speak`, `synth`, `demo-all`, and `demo-ab`).

mod chat;
pub use self::chat::cmd_chat;

mod extract;
pub use self::extract::cmd_extract;
pub use self::extract::cmd_extract_hidden;

mod speak;
pub use self::speak::cmd_demo_ab;
pub use self::speak::cmd_demo_all;
pub use self::speak::cmd_speak;
pub use self::speak::cmd_speak_batch;
pub use self::speak::cmd_speak_raw;
pub use self::speak::cmd_speak_tags;
pub use self::speak::cmd_synth;
