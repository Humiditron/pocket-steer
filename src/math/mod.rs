/*
######################################################
||                                                  ||
||  File:       mod.rs                              ||
||  Abstract:   Riemannian, CORAL, and Bures math.  ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Pure-Rust `f64` linear algebra and geometric voice-steering subsystem:
//!
//! - **Tangent-Space ZCA + Fréchet Mean** on the hypersphere $S^{D-1}$ for 1D
//!   speaker vectors and `--master` timbre lock.
//! - **CORAL** (Correlation Alignment) for full-covariance frame matching.
//! - **Gaussian Wasserstein-2 (Bures) Barycenter** for multi-frame voice prompts.

mod bures;
pub use self::bures::PromptDistView;
pub use self::bures::bures_barycenter_steer;

mod coral;
pub use self::coral::coral_align_frames;

mod linalg;
pub use self::linalg::SpeakerSubspace;
pub use self::linalg::ThinCovFactor;

mod spherical;
pub use self::spherical::effective_convex_weights;
pub use self::spherical::frechet_mean_sphere;
pub use self::spherical::normalize_unit;
pub use self::spherical::pull_toward_master_riemannian;
pub use self::spherical::spherical_exp;
pub use self::spherical::spherical_log;
