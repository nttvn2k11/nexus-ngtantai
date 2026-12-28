pub mod args;
pub mod commands;

pub use args::Cli;

use clap::Parser;

pub fn run() -> i32 {
    if let Ok(env) = std::env::var("NEXUS_LOG") {
        match env.as_str() {
            "debug" => crate::error::log_set_level(crate::error::LogLevel::Debug),
            "info" => crate::error::log_set_level(crate::error::LogLevel::Info),
            "warn" => crate::error::log_set_level(crate::error::LogLevel::Warn),
            "error" => crate::error::log_set_level(crate::error::LogLevel::Error),
            _ => {}
        }
    }
    let cli = Cli::parse();
    cli.cmd.run()
}
