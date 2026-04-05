//! Golden output comparison tests.
//!
//! These tests verify that the Burn implementation produces outputs matching
//! the Python PyTorch model. They require:
//! 1. The 150M checkpoint at `burn_checkpoints/150M/checkpoint-step=00500000.ckpt`
//! 2. Golden activations at `golden_data/150M_golden.safetensors`
//!
//! Generate golden data:
//!   python scripts/export_golden_activations.py \
//!     --checkpoint burn_checkpoints/150M/checkpoint-step=00500000.ckpt \
//!     --config config/policy_model/150M.yaml \
//!     --output golden_data/150M_golden.safetensors
//!
//! Run tests:
//!   cargo test -p elefant_burn --test golden_output -- --ignored

use burn::backend::NdArray;
use burn::tensor::Tensor;
use safetensors::SafeTensors;

use elefant_burn::config::PolicyTransformerConfig;
use elefant_burn::weight_loader::load_policy_transformer_from_ckpt;

type B = NdArray<f32>;

const GOLDEN_PATH: &str = "golden_data/150M_golden.safetensors";
const CKPT_PATH: &str = "burn_checkpoints/150M/checkpoint-step=00500000.ckpt";
const CONFIG_PATH: &str = "config/policy_model/150M.yaml";

/// Stack size for test threads (64 MB — debug-mode checkpoint loading is deep).
const STACK_SIZE: usize = 64 * 1024 * 1024;

// ============================================================================
// Helpers
// ============================================================================

/// Load a named f32 tensor from a SafeTensors file as a Burn tensor.
fn load_golden<const D: usize>(st: &SafeTensors, name: &str) -> Tensor<B, D> {
    let view = st
        .tensor(name)
        .unwrap_or_else(|e| panic!("Golden tensor '{}' not found: {}", name, e));

    assert_eq!(
        view.dtype(),
        safetensors::Dtype::F32,
        "Expected F32 for tensor '{}'",
        name
    );

    let shape: [usize; D] = view
        .shape()
        .try_into()
        .unwrap_or_else(|_| {
            panic!(
                "Tensor '{}' has {} dims, expected {}",
                name,
                view.shape().len(),
                D
            )
        });

    let data = view.data();
    let floats: Vec<f32> = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    let device = Default::default();
    Tensor::<B, 1>::from_floats(floats.as_slice(), &device).reshape(shape)
}

/// Assert two tensors are approximately equal. Prints max diff on failure.
fn assert_close<const D: usize>(actual: Tensor<B, D>, expected: Tensor<B, D>, tol: f32, name: &str) {
    let diff = (actual.clone() - expected.clone()).abs();
    let max_diff: f32 = diff.clone().max().into_scalar();
    let mean_diff: f32 = diff.mean().into_scalar();
    println!("  {name}: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e} (tol={tol:.0e})");
    assert!(
        max_diff < tol,
        "{name}: max absolute difference {max_diff:.6e} exceeds tolerance {tol:.0e}"
    );
}

/// Resolve path relative to workspace root (one level up from elefant_burn/).
fn workspace_path(relative: &str) -> String {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    format!("{manifest_dir}/../{relative}")
}

/// Check if required files exist, load golden bytes + config.
fn check_golden_files() -> (Vec<u8>, PolicyTransformerConfig) {
    let golden_path = workspace_path(GOLDEN_PATH);
    let ckpt_path = workspace_path(CKPT_PATH);
    let config_path = workspace_path(CONFIG_PATH);

    if !std::path::Path::new(&golden_path).exists() {
        panic!(
            "Golden data not found at {golden_path}. Run:\n  \
             python scripts/export_golden_activations.py \
             --checkpoint {ckpt_path} --config {config_path} \
             --output {golden_path}"
        );
    }
    if !std::path::Path::new(&ckpt_path).exists() {
        panic!("Checkpoint not found at {ckpt_path}. Download the 150M model first.");
    }

    let golden_bytes = std::fs::read(&golden_path).expect("Failed to read golden data");
    let config = PolicyTransformerConfig::from_yaml(&config_path)
        .expect("Failed to parse config");

    (golden_bytes, config)
}

/// Load the model from checkpoint.
fn load_model(config: &PolicyTransformerConfig) -> elefant_burn::model::policy::PolicyCausalTransformer<B> {
    let device = Default::default();
    let ckpt_path = workspace_path(CKPT_PATH);
    load_policy_transformer_from_ckpt::<B>(config, &ckpt_path, &device)
        .expect("Failed to load model from checkpoint")
}

/// Run a test body on a thread with a large stack (debug builds overflow otherwise).
fn run_with_large_stack(f: impl FnOnce() + Send + 'static) {
    let builder = std::thread::Builder::new().stack_size(STACK_SIZE);
    let handler = builder.spawn(f).expect("Failed to spawn test thread");
    handler.join().expect("Test thread panicked");
}

// ============================================================================
// Tests
// ============================================================================

#[test]
#[ignore]
fn golden_rms_norm() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 3> = load_golden(&st, "rms_norm_input");
        let expected: Tensor<B, 3> = load_golden(&st, "rms_norm_output");

        let actual = model.transformer.layers[0].self_attention_norm.forward(input);

        assert_close(actual, expected, 1e-5, "rms_norm");
    });
}

#[test]
#[ignore]
fn golden_rope_cos_sin() {
    let (golden_bytes, config) = check_golden_files();
    let st = SafeTensors::deserialize(&golden_bytes).unwrap();

    let expected_cos: Tensor<B, 2> = load_golden(&st, "rope_cos");
    let expected_sin: Tensor<B, 2> = load_golden(&st, "rope_sin");

    let head_dim = config.transformer.head_dim();
    let rope = elefant_burn::model::rope::RopeConfig::new(head_dim)
        .with_max_seq_len(4096)
        .with_base(config.transformer.rope_base)
        .init();

    let half_dim = head_dim / 2;
    let n_pos = 12usize;
    let device = Default::default();

    let cos_data = &rope.cos_data[..n_pos * half_dim];
    let sin_data = &rope.sin_data[..n_pos * half_dim];

    let actual_cos = Tensor::<B, 1>::from_floats(cos_data, &device)
        .reshape([n_pos, half_dim]);
    let actual_sin = Tensor::<B, 1>::from_floats(sin_data, &device)
        .reshape([n_pos, half_dim]);

    assert_close(actual_cos, expected_cos, 1e-6, "rope_cos");
    assert_close(actual_sin, expected_sin, 1e-6, "rope_sin");
}

#[test]
#[ignore]
fn golden_rope_apply() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 4> = load_golden(&st, "rope_input");
        let expected: Tensor<B, 4> = load_golden(&st, "rope_output");

        let device = Default::default();
        let positions: Vec<i64> = (0..12).collect();
        let input_pos = Tensor::<B, 1, burn::tensor::Int>::from_ints(positions.as_slice(), &device);

        let actual = model.transformer.layers[0]
            .self_attention
            .rope
            .forward(input, Some(input_pos));

        assert_close(actual, expected, 1e-5, "rope_apply");
    });
}

#[test]
#[ignore]
fn golden_swiglu_ffn() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 3> = load_golden(&st, "ffn_input");
        let expected: Tensor<B, 3> = load_golden(&st, "ffn_output");

        let actual = model.transformer.layers[0].ffn.forward(input);

        assert_close(actual, expected, 1e-4, "swiglu_ffn");
    });
}

#[test]
#[ignore]
fn golden_attention() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 3> = load_golden(&st, "attn_input");
        let expected: Tensor<B, 3> = load_golden(&st, "attn_output");

        let device = Default::default();
        let positions: Vec<i64> = (0..12).collect();
        let input_pos = Tensor::<B, 1, burn::tensor::Int>::from_ints(positions.as_slice(), &device);

        let (actual, _kv) = model.transformer.layers[0]
            .self_attention
            .forward(input, Some(input_pos), None);

        assert_close(actual, expected, 1e-4, "attention");
    });
}

#[test]
#[ignore]
fn golden_transformer_layer() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 3> = load_golden(&st, "layer_input");
        let expected: Tensor<B, 3> = load_golden(&st, "layer_output");

        let device = Default::default();
        let positions: Vec<i64> = (0..12).collect();
        let input_pos = Tensor::<B, 1, burn::tensor::Int>::from_ints(positions.as_slice(), &device);

        let (actual, _kv) = model.transformer.layers[0].forward(input, Some(input_pos), None);

        assert_close(actual, expected, 1e-4, "transformer_layer");
    });
}

#[test]
#[ignore]
fn golden_efficientnet() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 4> = load_golden(&st, "efficientnet_input");
        let expected: Tensor<B, 4> = load_golden(&st, "efficientnet_output");

        let actual = model.image_tokenizer.efficientnet.forward(input);

        assert_close(actual, expected, 2e-3, "efficientnet");
    });
}

#[test]
#[ignore]
fn golden_image_tokenizer() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 5> = load_golden(&st, "image_tokenizer_input");
        let expected: Tensor<B, 4> = load_golden(&st, "image_tokenizer_output");

        let actual = model.image_tokenizer.forward(input);

        assert_close(actual, expected, 5e-4, "image_tokenizer");
    });
}

#[test]
#[ignore]
fn golden_full_transformer() {
    run_with_large_stack(|| {
        let (golden_bytes, config) = check_golden_files();
        let st = SafeTensors::deserialize(&golden_bytes).unwrap();
        let model = load_model(&config);

        let input: Tensor<B, 3> = load_golden(&st, "full_transformer_input");
        let expected: Tensor<B, 3> = load_golden(&st, "full_transformer_output");

        let device = Default::default();
        let positions: Vec<i64> = (0..12).collect();
        let input_pos = Tensor::<B, 1, burn::tensor::Int>::from_ints(positions.as_slice(), &device);

        let (actual, _kv_caches) = model.transformer.forward(input, Some(input_pos), None);

        assert_close(actual, expected, 1e-3, "full_transformer");
    });
}
