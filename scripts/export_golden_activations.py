#!/usr/bin/env python3
"""Export golden activations from the Python model for Rust comparison tests.

Usage:
    python scripts/export_golden_activations.py \
        --checkpoint burn_checkpoints/150M/checkpoint-step=00500000.ckpt \
        --config config/policy_model/150M.yaml \
        --output golden_data/150M_golden.safetensors
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from elefant.im_tokenizer import get_tokenizer
from elefant.im_tokenizer.config import ConvTokenizerConfig, ImageTokenizerConfig
from elefant.policy_model.action_decoder import ActionDecoderConfig
from elefant.policy_model.policy_transformer import (
    PolicyCausalTransformer,
    PolicyCausalTransformerConfig,
)


def load_model(ckpt_path: str, config_path: str):
    """Load the model from checkpoint + YAML config."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    pm = raw["policy_model"]
    shared = raw["shared"]

    embed_dim = pm["transformer_dim"]
    text_embedding_shape = shared["text_tokenizer_config"]["text_embedding_shape"]
    text_token_size = text_embedding_shape[0]
    text_tokenizer_embed_dim = text_embedding_shape[1]

    # Image tokenizer
    conv_cfg = ConvTokenizerConfig(
        num_tokens=shared["tokenizer"]["conv_tokenizer_config"]["num_tokens"]
    )
    img_tok_config = ImageTokenizerConfig(type="conv", conv_tokenizer_config=conv_cfg)
    image_tokenizer = get_tokenizer(
        img_tok_config,
        embed_dim,
        shared["frame_height"],
        shared["frame_width"],
    )

    # n_action_tokens = 8 action outputs + 1 start token = 9
    n_action_tokens_decoder = 9
    n_action_tokens_transformer = 8

    transformer_config = PolicyCausalTransformerConfig(
        embed_dim=embed_dim,
        n_steps=shared["n_seq_timesteps"],
        n_transformer_layers=pm["n_transformer_layers"],
        n_q_head=pm["n_q_head"],
        n_kv_head=pm["n_kv_head"],
        mask_block_size=pm.get("mask_block_size", 128),
        n_thinking_tokens=pm["n_thinking_tokens"],
        attention_history_len=pm["attention_history_len"],
        model_type=pm.get("model_type", "dense"),
        action_decoder=ActionDecoderConfig(
            embed_dim=pm.get("action_decoder", {}).get("embed_dim", embed_dim),
            n_action_tokens=n_action_tokens_decoder,
            input_action_token_dim=embed_dim,
        ),
        n_kv_sink_tokens=pm.get("n_kv_sink_tokens", 0),
        n_action_tokens=n_action_tokens_transformer,
        text_token_size=text_token_size,
        text_tokenizer_embed_dim=text_tokenizer_embed_dim,
    )

    model = PolicyCausalTransformer(
        config=transformer_config,
        image_tokenizer=image_tokenizer,
        inference_mode=True,
    )

    # Load checkpoint weights
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]

    # Strip 'bc_transformer.' prefix
    stripped = {}
    for k, v in state_dict.items():
        if k.startswith("bc_transformer."):
            stripped[k[len("bc_transformer."):]] = v
        else:
            stripped[k] = v

    model.load_state_dict(stripped, strict=False)
    model = model.float().eval()

    # Force standard SDPA (no flex_attention block masks)
    for layer in model._transformer.transformer_layers:
        layer.self_attention.block_mask = None
        layer.self_attention.is_causal = True
    for layer in model.action_decoder.transformer_layers:
        layer.self_attention.block_mask = None
        layer.self_attention.is_causal = True

    return model, transformer_config


def export_golden_activations(model, config, output_path: str):
    """Run deterministic inputs through model sub-modules, save activations."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    tensors = {}
    embed_dim = config.embed_dim
    n_q_head = config.n_q_head
    head_dim = embed_dim // n_q_head
    half_dim = head_dim // 2

    # --- Test 1: RMSNorm ---
    print("Exporting: rms_norm")
    rms_input = torch.randn(1, 12, embed_dim, device=device)
    layer0_norm = model._transformer.transformer_layers[0].self_attention_norm
    with torch.no_grad():
        rms_output = layer0_norm(rms_input)
    tensors["rms_norm_input"] = rms_input
    tensors["rms_norm_output"] = rms_output

    # --- Test 2: RoPE cos/sin ---
    print("Exporting: rope_cos_sin")
    rope = model._transformer.pos_embeddings
    positions = torch.arange(0, 12, device=device)
    # rope.cache has shape [max_seq_len, half_dim, 2] (cos at [...,0], sin at [...,1])
    rope_cache = rope.cache[positions]  # [12, half_dim, 2]
    tensors["rope_positions"] = positions.float()
    tensors["rope_cos"] = rope_cache[..., 0].contiguous()  # [12, half_dim]
    tensors["rope_sin"] = rope_cache[..., 1].contiguous()  # [12, half_dim]

    # --- Test 3: RoPE application ---
    print("Exporting: rope_apply")
    torch.manual_seed(43)
    rope_input = torch.randn(1, 12, n_q_head, head_dim, device=device)
    with torch.no_grad():
        rope_output = rope(rope_input, input_pos=positions)
    tensors["rope_input"] = rope_input
    tensors["rope_output"] = rope_output

    # --- Test 4: SwiGLU FFN ---
    print("Exporting: swiglu_ffn")
    torch.manual_seed(44)
    ffn_input = torch.randn(1, 12, embed_dim, device=device)
    layer0_ffn = model._transformer.transformer_layers[0].ffn
    with torch.no_grad():
        ffn_result = layer0_ffn(ffn_input)
        ffn_output = ffn_result[0] if isinstance(ffn_result, tuple) else ffn_result
    tensors["ffn_input"] = ffn_input
    tensors["ffn_output"] = ffn_output

    # --- Test 5: Single attention layer ---
    print("Exporting: attention")
    torch.manual_seed(45)
    attn_input = torch.randn(1, 12, embed_dim, device=device)
    layer0_attn = model._transformer.transformer_layers[0].self_attention
    with torch.no_grad():
        attn_output, _ = layer0_attn(
            attn_input,
            input_pos=positions,
            flex_attention_mask=None,
            kv_cache_state=None,
        )
    tensors["attn_input"] = attn_input
    tensors["attn_output"] = attn_output

    # --- Test 6: Single transformer layer ---
    print("Exporting: transformer_layer")
    torch.manual_seed(46)
    layer_input = torch.randn(1, 12, embed_dim, device=device)
    layer0 = model._transformer.transformer_layers[0]
    with torch.no_grad():
        layer_result = layer0(
            layer_input,
            input_pos=positions,
            flex_attention_mask=None,
            kv_cache_state=None,
        )
        layer_output = layer_result[0] if isinstance(layer_result, tuple) else layer_result
    tensors["layer_input"] = layer_input
    tensors["layer_output"] = layer_output

    # --- Test 7: EfficientNet ---
    print("Exporting: efficientnet")
    torch.manual_seed(47)
    eff_input = torch.randn(1, 3, 192, 192, device=device)
    efficientnet = model.image_tokenizer.efficientnet_preprocess
    with torch.no_grad():
        eff_output = efficientnet(eff_input)
    tensors["efficientnet_input"] = eff_input
    tensors["efficientnet_output"] = eff_output

    # --- Test 8: Image tokenizer ---
    print("Exporting: image_tokenizer")
    torch.manual_seed(48)
    img_input = torch.randn(1, 1, 3, 192, 192, device=device)
    with torch.no_grad():
        img_output = model.image_tokenizer(img_input)
    tensors["image_tokenizer_input"] = img_input
    tensors["image_tokenizer_output"] = img_output

    # --- Test 9: Full transformer (all layers, no KV cache) ---
    print("Exporting: full_transformer")
    torch.manual_seed(49)
    n_layers = config.n_transformer_layers
    full_input = torch.randn(1, 12, embed_dim, device=device)
    with torch.no_grad():
        full_result = model._transformer(
            full_input,
            input_pos=positions,
            kv_cache_state=None,
        )
        full_output = full_result[0] if isinstance(full_result, tuple) else full_result
    tensors["full_transformer_input"] = full_input
    tensors["full_transformer_output"] = full_output
    tensors["full_transformer_input_pos"] = positions.float()

    # Ensure all tensors are float32 and contiguous
    final_tensors = {}
    for k, v in tensors.items():
        final_tensors[k] = v.float().contiguous()

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_file(final_tensors, output_path)
    print(f"Saved {len(final_tensors)} tensors to {output_path}")
    for k, v in sorted(final_tensors.items()):
        print(f"  {k}: {list(v.shape)}")


def main():
    parser = argparse.ArgumentParser(description="Export golden activations")
    parser.add_argument(
        "--checkpoint", required=True, help="Path to Lightning .ckpt file"
    )
    parser.add_argument("--config", required=True, help="Path to model YAML config")
    parser.add_argument(
        "--output",
        default="golden_data/150M_golden.safetensors",
        help="Output safetensors path",
    )
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint}...")
    model, config = load_model(args.checkpoint, args.config)
    print("Model loaded.")

    print("Exporting golden activations...")
    export_golden_activations(model, config, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
