#![allow(dangerous_implicit_autorefs)]

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod api;
pub mod cli;
pub mod core;
pub mod error;
pub mod gguf;
pub mod model;
pub mod platform;

pub use core::dtype::DType;
pub use core::tensor::Tensor;
pub use gguf::gguf::Gguf;
pub use model::engine::{Engine, EngineConfig};
pub use model::lookahead::Ngram;
pub use model::model::{Layer, Model, Scoring};
pub use model::sampler::{sample, SamplerParams};
pub use model::tokenizer::Tokenizer;
pub use platform::ThermalMode;

pub const NX_NAME: &str = "NEXUS";
