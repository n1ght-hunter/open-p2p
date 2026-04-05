//! Weight loading from PyTorch checkpoints using burn-import.
//!
//! Provides two loading paths:
//!
//! ## From pre-converted `.pt` file
//! ```rust,ignore
//! let model = load_policy_transformer::<B>(&config, "model.pt", &device)?;
//! ```
//!
//! ## Directly from Lightning `.ckpt` file
//! ```rust,ignore
//! let model = load_policy_transformer_from_ckpt::<B>(&config, "model.ckpt", &device)?;
//! ```
//!
//! ## How It Works
//!
//! `PyTorchFileRecorder` automatically handles:
//! - **Linear weight transposition**: PyTorch `[out, in]` → Burn `[in, out]`
//! - **BatchNorm renaming**: `weight` → `gamma`, `bias` → `beta`
//! - **LayerNorm renaming**: `weight` → `gamma`, `bias` → `beta`
//! - **Missing scalar fields**: defaults to `Default::default()` (0, 0.0, false)
//!
//! After loading, `restore_config_fields` fixes all scalar config values
//! (eps, head counts, dimensions, etc.) and recomputes RoPE caches.

use std::path::PathBuf;

use anyhow::Result;
use burn::module::Module;
use burn::record::{FullPrecisionSettings, Recorder};
use burn::tensor::backend::Backend;
use burn_import::pytorch::{LoadArgs, PyTorchFileRecorder};

use crate::config::PolicyTransformerConfig;
use crate::model::policy::PolicyCausalTransformer;
use crate::model::rope::RopeConfig;

// =============================================================================
// Key remapping for Lightning checkpoints
// =============================================================================

/// Build `LoadArgs` for loading a Lightning `.ckpt` file directly.
///
/// Configures `with_top_level_key("state_dict")` and all regex key remapping
/// rules to translate PyTorch state_dict keys to Burn module field paths.
///
/// The rules handle:
/// - Stripping the `bc_transformer.` Lightning module prefix
/// - Renaming transformer/decoder layer paths
/// - Remapping EfficientNet indexed layers to named struct fields
/// - Renaming MLP sequential indices to named fields
pub fn build_ckpt_load_args(ckpt_path: PathBuf) -> LoadArgs {
    let mut args = LoadArgs::new(ckpt_path).with_top_level_key("state_dict");

    for (pattern, replacement) in ckpt_key_remaps() {
        args = args.with_key_remap(pattern, replacement);
    }

    args
}

/// All regex key remapping rules for Lightning checkpoint → Burn module paths.
///
/// Rules are applied sequentially: each regex transforms the key, and the
/// next rule operates on the result. Order matters.
fn ckpt_key_remaps() -> Vec<(&'static str, &'static str)> {
    vec![
        // === Phase 1: Strip Lightning module prefix ===
        ("bc_transformer\\.(.*)", "$1"),
        // === Phase 2: Top-level component renames ===
        ("_transformer\\.transformer_layers", "transformer.layers"),
        (
            "action_decoder\\.transformer_layers",
            "action_decoder.layers",
        ),
        (
            "text_embedding_for_no_text_input",
            "text_embedding_for_no_text",
        ),
        (
            "image_tokenizer\\.mlp\\.0\\.",
            "image_tokenizer.mlp_linear.",
        ),
        (
            "image_tokenizer\\.mlp\\.1\\.",
            "image_tokenizer.mlp_layer_norm.",
        ),
        (
            "image_tokenizer\\.efficientnet_preprocess\\.",
            "image_tokenizer.efficientnet.",
        ),
        // === Phase 3: EfficientNet stem ===
        (
            "image_tokenizer\\.efficientnet\\.0\\.0\\.",
            "image_tokenizer.efficientnet.stem_conv.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.0\\.1\\.",
            "image_tokenizer.efficientnet.stem_bn.",
        ),
        // === Phase 4: EfficientNet stage identifiers ===
        // Map PyTorch indexed stages to Burn named fields.
        // Must come BEFORE block-internal rules so stage names are resolved first.
        (
            "image_tokenizer\\.efficientnet\\.1\\.0\\.",
            "image_tokenizer.efficientnet.stage1.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.2\\.0\\.",
            "image_tokenizer.efficientnet.stage2_0.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.2\\.1\\.",
            "image_tokenizer.efficientnet.stage2_1.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.3\\.0\\.",
            "image_tokenizer.efficientnet.stage3_0.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.3\\.1\\.",
            "image_tokenizer.efficientnet.stage3_1.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.4\\.0\\.",
            "image_tokenizer.efficientnet.stage4_0.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.4\\.1\\.",
            "image_tokenizer.efficientnet.stage4_1.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.4\\.2\\.",
            "image_tokenizer.efficientnet.stage4_2.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.5\\.0\\.",
            "image_tokenizer.efficientnet.stage5_0.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.5\\.1\\.",
            "image_tokenizer.efficientnet.stage5_1.",
        ),
        (
            "image_tokenizer\\.efficientnet\\.5\\.2\\.",
            "image_tokenizer.efficientnet.stage5_2.",
        ),
        // === Phase 5: Stage 1 block internals (no expand layer) ===
        // expand_ratio=1: block.0=depthwise, block.1=SE, block.2=project
        ("stage1\\.block\\.0\\.0\\.", "stage1.depthwise_conv."),
        ("stage1\\.block\\.0\\.1\\.", "stage1.depthwise_bn."),
        ("stage1\\.block\\.1\\.fc1\\.", "stage1.se_reduce."),
        ("stage1\\.block\\.1\\.fc2\\.", "stage1.se_expand."),
        ("stage1\\.block\\.2\\.0\\.", "stage1.project_conv."),
        ("stage1\\.block\\.2\\.1\\.", "stage1.project_bn."),
        // === Phase 6: Stages 2-5 block internals (with expand layer) ===
        // expand_ratio>1: block.0=expand, block.1=depthwise, block.2=SE, block.3=project
        // Uses capture group to match any stage2_0..stage5_2.
        (
            "(stage[2-5]_[0-2])\\.block\\.0\\.0\\.",
            "$1.expand_conv.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.0\\.1\\.",
            "$1.expand_bn.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.1\\.0\\.",
            "$1.depthwise_conv.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.1\\.1\\.",
            "$1.depthwise_bn.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.2\\.fc1\\.",
            "$1.se_reduce.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.2\\.fc2\\.",
            "$1.se_expand.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.3\\.0\\.",
            "$1.project_conv.",
        ),
        (
            "(stage[2-5]_[0-2])\\.block\\.3\\.1\\.",
            "$1.project_bn.",
        ),
    ]
}

// =============================================================================
// Model loading functions
// =============================================================================

/// Load a PolicyCausalTransformer from a pre-converted `.pt` file.
///
/// The `.pt` file should have keys already matching Burn module field paths
/// (produced by `scripts/convert_checkpoint.py`).
pub fn load_policy_transformer<B: Backend>(
    config: &PolicyTransformerConfig,
    weights_path: &str,
    device: &B::Device,
) -> Result<PolicyCausalTransformer<B>> {
    let model = config.init_model::<B>(device);

    let load_args = LoadArgs::new(weights_path.into());
    let record = PyTorchFileRecorder::<FullPrecisionSettings>::new()
        .load(load_args, device)
        .map_err(|e| anyhow::anyhow!("Failed to load PyTorch weights: {}", e))?;

    let mut model = model.load_record(record);
    restore_config_fields(config, &mut model, device);

    Ok(model)
}

/// Load a PolicyCausalTransformer directly from a Lightning `.ckpt` file.
///
/// Handles all key remapping automatically via regex rules.
/// No Python conversion step needed.
pub fn load_policy_transformer_from_ckpt<B: Backend>(
    config: &PolicyTransformerConfig,
    ckpt_path: &str,
    device: &B::Device,
) -> Result<PolicyCausalTransformer<B>> {
    let model = config.init_model::<B>(device);

    let load_args = build_ckpt_load_args(ckpt_path.into());
    let record = PyTorchFileRecorder::<FullPrecisionSettings>::new()
        .load(load_args, device)
        .map_err(|e| anyhow::anyhow!("Failed to load .ckpt weights: {}", e))?;

    let mut model = model.load_record(record);
    restore_config_fields(config, &mut model, device);

    Ok(model)
}

// =============================================================================
// Config restoration (fixes scalar fields after PyTorchFileRecorder loading)
// =============================================================================

/// Restore all non-tensor config fields that were overwritten by
/// PyTorchFileRecorder's default values.
///
/// This fixes:
/// - RMSNorm eps values (0.0 → 1e-6)
/// - Head counts and dimensions
/// - Boolean flags (is_causal, grouped_qa, use_residual)
/// - RoPE cos/sin caches (zeros → pre-computed values)
/// - ConvTokenizer dimensions
/// - ActionDecoder dimensions
pub fn restore_config_fields<B: Backend>(
    config: &PolicyTransformerConfig,
    model: &mut PolicyCausalTransformer<B>,
    device: &B::Device,
) {
    let embed_dim = config.transformer.embed_dim;
    let n_q_head = config.transformer.n_q_head;
    let n_kv_head = config.transformer.n_kv_head;
    let head_dim = config.transformer.head_dim();
    let rms_norm_eps = config.transformer.rms_norm_eps as f64;
    let hidden_dim = config.transformer.ffn_hidden_dim();

    // === Top-level scalars ===
    model.n_img_tokens = config.n_img_tokens();
    model.n_thinking_tokens = config.n_thinking_tokens;
    model.n_action_tokens = config.action_decoder.n_action_tokens;
    model.text_token_size = config.text_tokenizer.text_token_size;
    model.embed_dim = embed_dim;

    // === Image tokenizer scalars ===
    model.image_tokenizer.num_tokens = config.conv_tokenizer.num_tokens;
    model.image_tokenizer.embed_dim = embed_dim;
    let conv_cfg = crate::model::conv_tokenizer::ConvTokenizerConfig::new()
        .with_num_tokens(config.conv_tokenizer.num_tokens)
        .with_embed_dim(embed_dim)
        .with_frame_height(config.conv_tokenizer.frame_height)
        .with_frame_width(config.conv_tokenizer.frame_width);
    model.image_tokenizer.n_output_features = conv_cfg.n_output_features();

    // === EfficientNet MBConv use_residual flags ===
    restore_efficientnet_config(model);

    // === Main transformer layers ===
    for layer in &mut model.transformer.layers {
        restore_transformer_layer_config(
            layer, embed_dim, n_q_head, n_kv_head, head_dim, rms_norm_eps, hidden_dim,
            config.transformer.rope_base, device,
        );
    }

    // === Action decoder ===
    // Action decoder uses default n_q_head=8, n_kv_head=8 (from Burn ActionDecoderConfig)
    let ad_n_q_head = 8;
    let ad_n_kv_head = 8;
    let ad_head_dim = config.action_decoder.embed_dim / ad_n_q_head;

    model.action_decoder.n_action_tokens = config.action_decoder.n_action_tokens;
    model.action_decoder.embed_dim = config.action_decoder.embed_dim;
    model.action_decoder.n_kv_head = ad_n_kv_head;
    model.action_decoder.head_dim = ad_head_dim;

    for layer in &mut model.action_decoder.layers {
        let ad_hidden_dim = {
            let hidden_raw = 2 * 4 * config.action_decoder.embed_dim / 3;
            ((hidden_raw + 7) / 8) * 8
        };
        restore_transformer_layer_config(
            layer, config.action_decoder.embed_dim, ad_n_q_head, ad_n_kv_head,
            ad_head_dim, rms_norm_eps, ad_hidden_dim, config.transformer.rope_base, device,
        );
    }
}

/// Restore config fields for a single transformer layer.
fn restore_transformer_layer_config<B: Backend>(
    layer: &mut crate::model::transformer::TransformerLayer<B>,
    _embed_dim: usize,
    n_q_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    hidden_dim: usize,
    rope_base: usize,
    _device: &B::Device,
) {
    // RMSNorm eps
    layer.self_attention_norm.eps = rms_norm_eps;
    layer.ffn_norm.eps = rms_norm_eps;
    layer.self_attention.q_norm.eps = rms_norm_eps;
    layer.self_attention.k_norm.eps = rms_norm_eps;

    // Attention config
    layer.self_attention.n_q_head = n_q_head;
    layer.self_attention.n_kv_head = n_kv_head;
    layer.self_attention.head_dim = head_dim;
    layer.self_attention.grouped_qa = n_q_head != n_kv_head;
    layer.self_attention.is_causal = true;

    // Recompute RoPE caches (not in checkpoint, skipped via Ignored)
    layer.self_attention.rope = burn::module::Ignored(
        RopeConfig::new(head_dim)
            .with_max_seq_len(4096)
            .with_base(rope_base)
            .init(),
    );

    // FFN hidden dim
    layer.ffn.hidden_dim = hidden_dim;
}

/// Restore EfficientNet MBConv use_residual flags.
fn restore_efficientnet_config<B: Backend>(model: &mut PolicyCausalTransformer<B>) {
    let eff = &mut model.image_tokenizer.efficientnet;

    eff.stage1.use_residual = false;

    eff.stage2_0.use_residual = false;
    eff.stage2_1.use_residual = true;

    eff.stage3_0.use_residual = false;
    eff.stage3_1.use_residual = true;

    eff.stage4_0.use_residual = false;
    eff.stage4_1.use_residual = true;
    eff.stage4_2.use_residual = true;

    eff.stage5_0.use_residual = false;
    eff.stage5_1.use_residual = true;
    eff.stage5_2.use_residual = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::Regex;

    /// Apply the key remap rules to a key (simulates what PyTorchFileRecorder does).
    fn apply_remaps(key: &str, rules: &[(&str, &str)]) -> String {
        let mut result = key.to_string();
        for (pattern, replacement) in rules {
            let re = Regex::new(pattern).unwrap();
            result = re.replace_all(&result, *replacement).to_string();
        }
        result
    }

    #[test]
    fn test_key_remap_transformer() {
        let rules = ckpt_key_remaps();
        assert_eq!(
            apply_remaps(
                "bc_transformer._transformer.transformer_layers.0.self_attention.c_attn.weight",
                &rules
            ),
            "transformer.layers.0.self_attention.c_attn.weight"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer._transformer.transformer_layers.21.ffn.w13.weight",
                &rules
            ),
            "transformer.layers.21.ffn.w13.weight"
        );
    }

    #[test]
    fn test_key_remap_action_decoder() {
        let rules = ckpt_key_remaps();
        assert_eq!(
            apply_remaps(
                "bc_transformer.action_decoder.transformer_layers.2.ffn_norm.scale",
                &rules
            ),
            "action_decoder.layers.2.ffn_norm.scale"
        );
    }

    #[test]
    fn test_key_remap_text_embed() {
        let rules = ckpt_key_remaps();
        assert_eq!(
            apply_remaps("bc_transformer.text_embedding_for_no_text_input", &rules),
            "text_embedding_for_no_text"
        );
        assert_eq!(
            apply_remaps("bc_transformer.text_embed_mlp.weight", &rules),
            "text_embed_mlp.weight"
        );
    }

    #[test]
    fn test_key_remap_efficientnet_stem() {
        let rules = ckpt_key_remaps();
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.0.0.weight",
                &rules
            ),
            "image_tokenizer.efficientnet.stem_conv.weight"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.0.1.running_mean",
                &rules
            ),
            "image_tokenizer.efficientnet.stem_bn.running_mean"
        );
    }

    #[test]
    fn test_key_remap_efficientnet_stage1() {
        let rules = ckpt_key_remaps();
        // Stage 1 (no expand): block.0=depthwise, block.1=SE, block.2=project
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.1.0.block.0.0.weight",
                &rules
            ),
            "image_tokenizer.efficientnet.stage1.depthwise_conv.weight"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.1.0.block.1.fc1.weight",
                &rules
            ),
            "image_tokenizer.efficientnet.stage1.se_reduce.weight"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.1.0.block.2.0.weight",
                &rules
            ),
            "image_tokenizer.efficientnet.stage1.project_conv.weight"
        );
    }

    #[test]
    fn test_key_remap_efficientnet_stage2_expand() {
        let rules = ckpt_key_remaps();
        // Stage 2 (with expand): block.0=expand, block.1=depthwise, block.2=SE, block.3=project
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.2.0.block.0.0.weight",
                &rules
            ),
            "image_tokenizer.efficientnet.stage2_0.expand_conv.weight"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.2.0.block.1.1.running_var",
                &rules
            ),
            "image_tokenizer.efficientnet.stage2_0.depthwise_bn.running_var"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.efficientnet_preprocess.5.2.block.3.0.weight",
                &rules
            ),
            "image_tokenizer.efficientnet.stage5_2.project_conv.weight"
        );
    }

    #[test]
    fn test_key_remap_mlp() {
        let rules = ckpt_key_remaps();
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.mlp.0.weight",
                &rules
            ),
            "image_tokenizer.mlp_linear.weight"
        );
        assert_eq!(
            apply_remaps(
                "bc_transformer.image_tokenizer.mlp.1.bias",
                &rules
            ),
            "image_tokenizer.mlp_layer_norm.bias"
        );
    }
}
