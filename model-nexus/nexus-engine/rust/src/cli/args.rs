use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::error::NX_VERSION;
use crate::model::model::Scoring;
use crate::platform::ThermalMode;

#[derive(Parser)]
#[command(
    name = "nexus",
    display_name = "NEXUS",
    version = NX_VERSION,
    about = "NEXUS - native GGUF inference engine",
    long_about = "NEXUS - native GGUF inference engine.\n\nLoads GGUF v3 files directly, runs a quantized decoder stack with a paged KV\ncache and a lossless n-gram lookahead proposer, and serves an OpenAI-compatible\nHTTP API.",
    propagate_version = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Cmd,
}

#[derive(Subcommand)]
pub enum Cmd {
    Info(InfoArgs),
    Tokenize(TokenizeArgs),
    Run(RunArgs),
    Bench(BenchArgs),
    Mem(MemArgs),
    Serve(ServeArgs),
    Version,
}

#[derive(Args)]
pub struct InfoArgs {
    #[arg(long, value_name = "FILE")]
    pub model: String,
}

#[derive(Args)]
pub struct TokenizeArgs {
    #[arg(long, value_name = "FILE")]
    pub model: String,
    #[arg(long, value_name = "TEXT")]
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ScoringArg {
    LensDot,
    Angular,
    DotProduct,
}

impl ScoringArg {
    pub fn to_scoring(self) -> Scoring {
        match self {
            ScoringArg::LensDot => Scoring::LensDot,
            ScoringArg::Angular => Scoring::Angular,
            ScoringArg::DotProduct => Scoring::Dot,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ThermalArg {
    Off,
    Auto,
    Cool,
    Quiet,
}

impl ThermalArg {
    pub fn to_mode(self) -> ThermalMode {
        match self {
            ThermalArg::Off => ThermalMode::Off,
            ThermalArg::Auto => ThermalMode::Auto,
            ThermalArg::Cool => ThermalMode::Cool,
            ThermalArg::Quiet => ThermalMode::Quiet,
        }
    }
}

#[derive(Args)]
pub struct RunArgs {
    #[arg(long, value_name = "FILE")]
    pub model: String,
    #[arg(long, value_name = "TEXT")]
    pub prompt: Option<String>,
    #[arg(long)]
    pub chat: bool,
    #[arg(long, value_name = "TEXT")]
    pub system: Option<String>,
    #[arg(long, value_name = "TEXT")]
    pub user: Option<String>,
    #[arg(long, value_name = "N", default_value_t = 256)]
    pub max_tokens: i32,
    #[arg(long, value_name = "T", default_value_t = 0.0)]
    pub temperature: f32,
    #[arg(long, value_name = "N", default_value_t = 40)]
    pub top_k: i32,
    #[arg(long, value_name = "P", default_value_t = 0.95)]
    pub top_p: f32,
    #[arg(long, value_name = "R", default_value_t = 1.05)]
    pub repeat_penalty: f32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub seed: u64,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub min_tokens: i32,
    #[arg(long, value_name = "B", default_value_t = 0.0, allow_hyphen_values = true)]
    pub eos_bias: f32,
    #[arg(long, value_name = "B", default_value_t = 0.0, allow_hyphen_values = true)]
    pub nl_bias: f32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub ctx: i32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub threads: i32,
    #[arg(long, value_enum, default_value_t = ThermalArg::Auto)]
    pub thermal: ThermalArg,
    #[arg(long, value_name = "C", default_value_t = 0.0)]
    pub max_temp: f32,
    #[arg(long)]
    pub kv_f32: bool,
    #[arg(long)]
    pub kv_i8: bool,
    #[arg(long, value_enum)]
    pub scoring: Option<ScoringArg>,
    #[arg(long, value_name = "R", default_value_t = 0.0)]
    pub recency_rate: f32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub window: i32,
    #[arg(long, value_name = "N", default_value_t = 2)]
    pub lookahead: i32,
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub max_candidates: i32,
    #[arg(long, value_name = "K", default_value_t = 0)]
    pub moe_top_k: i32,
    #[arg(long, value_name = "P", default_value_t = 0.0)]
    pub moe_min_weight: f32,
    #[arg(long)]
    pub stream_lines: bool,
}

#[derive(Args)]
pub struct BenchArgs {
    #[arg(long, value_name = "FILE")]
    pub model: String,
    #[arg(long, value_name = "TEXT", default_value = "The capital of Vietnam is")]
    pub prompt: String,
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub tokens: i32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub ctx: i32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub threads: i32,
    #[arg(long, value_enum, default_value_t = ThermalArg::Auto)]
    pub thermal: ThermalArg,
    #[arg(long, value_name = "C", default_value_t = 0.0)]
    pub max_temp: f32,
    #[arg(long, value_name = "N", default_value_t = 2)]
    pub lookahead: i32,
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub max_candidates: i32,
    #[arg(long)]
    pub kv_f32: bool,
    #[arg(long)]
    pub kv_i8: bool,
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub lanes: i32,
    #[arg(long, value_name = "K", default_value_t = 0)]
    pub moe_top_k: i32,
    #[arg(long, value_name = "P", default_value_t = 0.0)]
    pub moe_min_weight: f32,
}

#[derive(Args)]
pub struct MemArgs {
    #[arg(long, value_name = "FILE")]
    pub model: String,
    #[arg(long, value_name = "N")]
    pub ctx: Option<i32>,
    #[arg(long)]
    pub kv_f32: bool,
    #[arg(long)]
    pub kv_i8: bool,
}

#[derive(Args)]
pub struct ServeArgs {
    #[arg(long, value_name = "FILE")]
    pub model: String,
    #[arg(long, value_name = "HOST", default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, value_name = "PORT", default_value_t = 8080)]
    pub port: u16,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub ctx: i32,
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub threads: i32,
    #[arg(long, value_enum, default_value_t = ThermalArg::Auto)]
    pub thermal: ThermalArg,
    #[arg(long, value_name = "C", default_value_t = 0.0)]
    pub max_temp: f32,
    #[arg(long, value_name = "N", default_value_t = 256)]
    pub max_batch: i32,
    #[arg(long, value_name = "N", default_value_t = 2)]
    pub lanes: i32,
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,
    #[arg(long)]
    pub verbose: bool,
}

