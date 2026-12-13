// SPDX-License-Identifier: MPL-2.0
// src/color/shapes.rs
//! Shape handling and broadcasting (re‑export of `metrics::map_pairs`).
//!
//! This unit provides the runtime broadcasting logic required by all
//! Delta‑E metrics and other pairwise functions. The implementation
//! lives in `crate::color::metrics`.

pub use crate::color::metrics::map_pairs;
