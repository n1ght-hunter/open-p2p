//! Download and convert Lightning checkpoints to Burn's native `.mpk` format.
//!
//! # Usage
//!
//! Download from HuggingFace and convert in one step:
//! ```bash
//! cargo run --bin convert_ckpt -- --download 1200M --output model
//! ```
//!
//! Convert a local checkpoint:
//! ```bash
//! cargo run --bin convert_ckpt -- --checkpoint path/to/model.ckpt --output model
//! ```

use anyhow::{bail, Context, Result};
use burn::backend::NdArray;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder};
use burn_import::pytorch::PyTorchFileRecorder;
use clap::Parser;
use std::path::PathBuf;

use elefant_burn::config::PolicyTransformerConfig;
use elefant_burn::weight_loader::{build_ckpt_load_args, restore_config_fields};

type B = NdArray;

const HF_REPO: &str = "guaguaa/open-p2p";

#[derive(Parser, Debug)]
#[command(
    name = "convert_ckpt",
    about = "Download and convert Lightning checkpoints to Burn .mpk format"
)]
struct Args {
    /// Download a model size from HuggingFace (150M, 300M, 600M, 1200M)
    #[arg(short, long, value_parser = ["150M", "300M", "600M", "1200M"])]
    download: Option<String>,

    /// Path to a local .ckpt file (alternative to --download)
    #[arg(short, long)]
    checkpoint: Option<PathBuf>,

    /// Output path (without extension; .mpk is appended automatically)
    #[arg(short, long)]
    output: PathBuf,

    /// Optional YAML config file (uses 1200M defaults if omitted)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Print debug info during loading (shows key remapping)
    #[arg(long)]
    debug: bool,
}

/// Download a checkpoint from HuggingFace Hub, returning the local cached path.
fn download_checkpoint(size: &str) -> Result<PathBuf> {
    let api = hf_hub::api::sync::Api::new().context("Failed to initialize HuggingFace API")?;
    let repo = api.model(HF_REPO.to_string());

    let ckpt_filename = format!("{size}/checkpoint-step=00500000.ckpt");
    println!("Downloading {ckpt_filename} from {HF_REPO}...");

    let path = repo
        .get(&ckpt_filename)
        .context("Failed to download checkpoint")?;

    println!("Downloaded to: {}", path.display());
    Ok(path)
}

/// Optionally download the model config YAML from HuggingFace Hub.
fn download_config(size: &str) -> Result<PathBuf> {
    let api = hf_hub::api::sync::Api::new().context("Failed to initialize HuggingFace API")?;
    let repo = api.model(HF_REPO.to_string());

    let config_filename = format!("{size}/model_config.yaml");
    println!("Downloading {config_filename}...");

    let path = repo
        .get(&config_filename)
        .context("Failed to download config")?;

    Ok(path)
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Resolve checkpoint path
    let (ckpt_path, downloaded_size) = match (&args.download, &args.checkpoint) {
        (Some(size), None) => {
            let path = download_checkpoint(size)?;
            (path, Some(size.clone()))
        }
        (None, Some(path)) => {
            if !path.exists() {
                bail!("Checkpoint not found: {}", path.display());
            }
            (path.clone(), None)
        }
        (Some(_), Some(_)) => bail!("Specify either --download or --checkpoint, not both"),
        (None, None) => bail!("Specify --download <SIZE> or --checkpoint <PATH>"),
    };

    // Resolve config
    let config = if let Some(config_path) = &args.config {
        let path_str = config_path.to_str().context("Invalid config path")?;
        PolicyTransformerConfig::from_yaml(path_str)?
    } else if let Some(size) = &downloaded_size {
        // Try downloading the matching config from HuggingFace
        match download_config(size) {
            Ok(config_path) => {
                let path_str = config_path.to_str().context("Invalid config path")?;
                match PolicyTransformerConfig::from_yaml(path_str) {
                    Ok(config) => config,
                    Err(e) => {
                        eprintln!("Warning: could not parse downloaded config ({e}), using defaults");
                        PolicyTransformerConfig::default()
                    }
                }
            }
            Err(e) => {
                eprintln!("Warning: could not download config ({e}), using defaults");
                PolicyTransformerConfig::default()
            }
        }
    } else {
        PolicyTransformerConfig::default()
    };

    println!("Loading checkpoint: {}", ckpt_path.display());
    let device = Default::default();

    // Build LoadArgs with all key remapping rules
    let mut load_args = build_ckpt_load_args(ckpt_path);
    if args.debug {
        load_args = load_args.with_debug_print();
    }

    // Load weights from .ckpt
    let record = PyTorchFileRecorder::<FullPrecisionSettings>::new()
        .load(load_args, &device)
        .context("Failed to load .ckpt weights")?;

    // Initialize model and apply weights
    println!("Initializing model...");
    let model = config.init_model::<B>(&device);
    let mut model = model.load_record(record);
    restore_config_fields(&config, &mut model, &device);

    // Save to .mpk
    let output_str = args.output.to_str().context("Invalid output path")?;
    println!("Saving to: {output_str}.mpk");
    model
        .save_file(output_str, &NamedMpkFileRecorder::<FullPrecisionSettings>::new())
        .context("Failed to save .mpk file")?;

    println!("Done!");
    Ok(())
}
