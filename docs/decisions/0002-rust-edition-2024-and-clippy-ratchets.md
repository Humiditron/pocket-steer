# 0002. Rust Edition 2024 and Ratcheted Clippy Lints

- **Status:** Accepted
- **Date:** 2026-12-22

## Context and Problem Statement

The Rust crate (`emotion-mlp-lab`) needed modern Edition 2024 ergonomics and consistent safety guardrails without causing unnecessary churn across dense numerical DSP and linear-algebra modules.

## Decision

Pin `edition = "2024"` in `Cargo.toml` and `style_edition = "2024"` in `rustfmt.toml`. Enable strict safety lints immediately (`unsafe_code = "forbid"`, `correctness = "deny"`, `suspicious = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `unwrap_in_result = "deny"`, `panic = "deny"`, `todo = "deny"`, `unimplemented = "deny"`, `wildcard_imports = "deny"`), while ratcheting `clippy.toml` thresholds to current high-water marks (`cognitive-complexity-threshold = 25`, `too-many-arguments-threshold = 7`). Allow `unwrap`/`expect` in tests via `clippy.toml`.

## Consequences

- **Positive:** Zero `unsafe`, zero production panic shortcuts, green `cargo clippy --all-targets -- -D warnings`, and immediate protection against regressions.
- **Negative:** Pre-existing nesting/argument-count hotspots remain until refactored incrementally; golden target values (`15` / `4` / `5`) are documented in `clippy.toml` comments.
