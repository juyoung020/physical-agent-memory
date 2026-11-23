//! pam-physics: MuJoCo 4.0.1 의 일부를 순수 Rust 로 옮긴 물리 엔진.
//! SO-101 팔 + 책상 + 볼록 물체 모델에 쓰는 요소 · 알고리즘만 담는다. 자세한 범위는 README.md.

#![allow(non_snake_case)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod math;
pub mod xml;
pub mod mesh;
pub mod spec;
pub mod mjcf;
pub mod model;
pub mod data;
pub mod compile;
pub mod smooth;
pub mod constraint;
pub mod solver;
pub mod collision;
pub mod forward;
pub mod api;
#[cfg(feature = "wasm-api")]
pub mod wasm;

pub use data::{Contact, Data};
pub use model::Model;
