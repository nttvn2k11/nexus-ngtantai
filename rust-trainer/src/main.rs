//! CLI benchmark & training runner for nexus-rust-trainer.

use nexus_rust_trainer::checkpoint::save_checkpoint;
use nexus_rust_trainer::dataset::ByteDataset;
use nexus_rust_trainer::{ModelConfig, TrainConfig, Trainer};
use std::env;
use std::time::Instant;

struct CliArgs {
    preset: String,
    steps: usize,
    seq_len: usize,
    lr: f32,
    data: Option<String>,
    save: Option<String>,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = env::args().collect();
    let mut cfg = CliArgs {
        preset: "tiny".to_string(),
        steps: 50,
        seq_len: 32,
        lr: 3e-3,
        data: None,
        save: None,
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                cfg.preset = args[i + 1].clone();
                i += 1;
            }
            "--steps" if i + 1 < args.len() => {
                cfg.steps = args[i + 1].parse().unwrap_or(cfg.steps);
                i += 1;
            }
            "--seq-len" if i + 1 < args.len() => {
                cfg.seq_len = args[i + 1].parse().unwrap_or(cfg.seq_len);
                i += 1;
            }
            "--lr" if i + 1 < args.len() => {
                cfg.lr = args[i + 1].parse().unwrap_or(cfg.lr);
                i += 1;
            }
            "--data" if i + 1 < args.len() => {
                cfg.data = Some(args[i + 1].clone());
                i += 1;
            }
            "--save" if i + 1 < args.len() => {
                cfg.save = Some(args[i + 1].clone());
                i += 1;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: nexus-train-rs [--preset tiny|small] [--steps N] [--seq-len N] [--lr F] [--data FILE] [--save FILE]"
                );
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }
    cfg
}

fn main() {
    let cli = parse_args();
    let model_cfg = match cli.preset.as_str() {
        "small" => ModelConfig::small(),
        _ => ModelConfig::tiny(),
    };
    let train_cfg = TrainConfig {
        learning_rate: cli.lr,
        min_lr: cli.lr * 0.1,
        total_steps: cli.steps,
        warmup_steps: (cli.steps / 10).max(1),
        seq_len: cli.seq_len,
        ..TrainConfig::default()
    };

    let mut dataset = match &cli.data {
        Some(path) => ByteDataset::from_file(path, model_cfg.vocab_size)
            .expect("failed to read dataset file"),
        None => ByteDataset::from_synthetic(cli.seq_len.max(64) * 4, model_cfg.vocab_size),
    };

    println!(
        "nexus-train-rs | preset={} | params={} | seq_len={} | steps={} | lr={:.2e} | tokens={}",
        cli.preset,
        model_cfg.num_parameters(),
        cli.seq_len,
        cli.steps,
        cli.lr,
        dataset.len()
    );

    let mut trainer = Trainer::new(model_cfg, train_cfg);
    let mut tokens = Vec::with_capacity(cli.seq_len);
    let mut targets = Vec::with_capacity(cli.seq_len);

    let t0 = Instant::now();
    let log_every = (cli.steps / 10).max(1);
    for step in 0..cli.steps {
        dataset.next_batch(cli.seq_len, &mut tokens, &mut targets);
        let m = trainer.train_step(step, &tokens, &targets);
        if step == 0 || (step + 1) % log_every == 0 || step + 1 == cli.steps {
            println!(
                "step {:4}/{} | loss={:.4} | grad_norm={:.4} | lr={:.2e} | {:.0} tok/s",
                m.step + 1,
                cli.steps,
                m.loss,
                m.grad_norm,
                m.lr,
                m.tokens_per_sec
            );
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let total_tokens = cli.steps * cli.seq_len;
    println!(
        "Done in {:.3}s ({:.0} avg tok/s)",
        elapsed,
        total_tokens as f64 / elapsed.max(1e-9)
    );

    if let Some(save_path) = &cli.save {
        save_checkpoint(&trainer.model, save_path).expect("failed to save checkpoint");
        println!("Saved checkpoint to {}", save_path);
    }
}
