#!/usr/bin/env python3
"""Convert Lightning checkpoint (.ckpt) to PyTorch (.pt) format for Burn RS inference.

This script remaps all state_dict keys to match the Burn module field paths
expected by PyTorchFileRecorder.

Usage:
    python scripts/convert_checkpoint.py \
        --checkpoint path/to/model.ckpt \
        --output path/to/model.pt \
        [--print-keys]
"""

import argparse
import re
import sys
from pathlib import Path

import torch


# ============================================================================
# EfficientNet key mapping
# ============================================================================

# PyTorch EfficientNet features[0:6] structure:
#   features.0    -> Stem (Conv2d + BN)
#   features.1.0  -> Stage 1: MBConv1 (expand_ratio=1)
#   features.2.{0,1}  -> Stage 2: MBConv6 x2
#   features.3.{0,1}  -> Stage 3: MBConv6 x2
#   features.4.{0,1,2} -> Stage 4: MBConv6 x3
#   features.5.{0,1,2} -> Stage 5: MBConv6 x3
#
# Burn field names:
#   stem_conv, stem_bn
#   stage1
#   stage2_0, stage2_1
#   stage3_0, stage3_1
#   stage4_0, stage4_1, stage4_2
#   stage5_0, stage5_1, stage5_2

PYTORCH_STAGE_TO_BURN = {
    "1.0": ("stage1", False),   # expand_ratio=1
    "2.0": ("stage2_0", True),  # expand_ratio=6
    "2.1": ("stage2_1", True),
    "3.0": ("stage3_0", True),
    "3.1": ("stage3_1", True),
    "4.0": ("stage4_0", True),
    "4.1": ("stage4_1", True),
    "4.2": ("stage4_2", True),
    "5.0": ("stage5_0", True),
    "5.1": ("stage5_1", True),
    "5.2": ("stage5_2", True),
}


def remap_mbconv_key(suffix: str, has_expand: bool) -> str:
    """Remap MBConv block internal keys.

    For expand_ratio=1 (no expand layer):
        block.0.0 -> depthwise_conv (Conv2d)
        block.0.1 -> depthwise_bn (BatchNorm)
        block.1.fc1 -> se_reduce (Conv2d)
        block.1.fc2 -> se_expand (Conv2d)
        block.2.0 -> project_conv (Conv2d)
        block.2.1 -> project_bn (BatchNorm)

    For expand_ratio>1:
        block.0.0 -> expand_conv (Conv2d)
        block.0.1 -> expand_bn (BatchNorm)
        block.1.0 -> depthwise_conv (Conv2d)
        block.1.1 -> depthwise_bn (BatchNorm)
        block.2.fc1 -> se_reduce (Conv2d)
        block.2.fc2 -> se_expand (Conv2d)
        block.3.0 -> project_conv (Conv2d)
        block.3.1 -> project_bn (BatchNorm)
    """
    if has_expand:
        mappings = {
            "block.0.0": "expand_conv",
            "block.0.1": "expand_bn",
            "block.1.0": "depthwise_conv",
            "block.1.1": "depthwise_bn",
            "block.2.fc1": "se_reduce",
            "block.2.fc2": "se_expand",
            "block.3.0": "project_conv",
            "block.3.1": "project_bn",
        }
    else:
        mappings = {
            "block.0.0": "depthwise_conv",
            "block.0.1": "depthwise_bn",
            "block.1.fc1": "se_reduce",
            "block.1.fc2": "se_expand",
            "block.2.0": "project_conv",
            "block.2.1": "project_bn",
        }

    for pt_prefix, burn_name in mappings.items():
        if suffix.startswith(pt_prefix):
            param_suffix = suffix[len(pt_prefix):]
            return f"{burn_name}{param_suffix}"

    raise ValueError(f"Unknown MBConv suffix: {suffix}")


def remap_efficientnet_key(key: str) -> str:
    """Remap a single EfficientNet key from PyTorch to Burn paths.

    Input key format (after stripping 'image_tokenizer.efficientnet_preprocess.'):
        0.0.weight -> stem_conv.weight
        0.1.weight -> stem_bn.weight
        1.0.block.0.0.weight -> stage1.depthwise_conv.weight
        2.0.block.0.0.weight -> stage2_0.expand_conv.weight
        etc.
    """
    # Stem conv: 0.0.*
    if key.startswith("0.0."):
        return "stem_conv." + key[4:]

    # Stem BN: 0.1.*
    if key.startswith("0.1."):
        return "stem_bn." + key[4:]

    # MBConv blocks: {stage}.{block}.block.{layer}.*
    for pt_id, (burn_name, has_expand) in PYTORCH_STAGE_TO_BURN.items():
        prefix = f"{pt_id}."
        if key.startswith(prefix):
            rest = key[len(prefix):]
            return f"{burn_name}.{remap_mbconv_key(rest, has_expand)}"

    raise ValueError(f"Unknown EfficientNet key: {key}")


# ============================================================================
# Full key remapping
# ============================================================================

def remap_key(key: str) -> str:
    """Remap a single PyTorch state_dict key to Burn module path.

    Expects keys with 'bc_transformer.' prefix already stripped.
    """
    # Image tokenizer - EfficientNet
    eff_prefix = "image_tokenizer.efficientnet_preprocess."
    if key.startswith(eff_prefix):
        rest = key[len(eff_prefix):]
        return "image_tokenizer.efficientnet." + remap_efficientnet_key(rest)

    # Image tokenizer - MLP
    if key.startswith("image_tokenizer.mlp.0."):
        return key.replace("image_tokenizer.mlp.0.", "image_tokenizer.mlp_linear.")
    if key.startswith("image_tokenizer.mlp.1."):
        return key.replace("image_tokenizer.mlp.1.", "image_tokenizer.mlp_layer_norm.")

    # Main transformer: _transformer.transformer_layers.{i} -> transformer.layers.{i}
    if key.startswith("_transformer.transformer_layers."):
        return key.replace("_transformer.transformer_layers.", "transformer.layers.")

    # Action decoder: action_decoder.transformer_layers.{i} -> action_decoder.layers.{i}
    if key.startswith("action_decoder.transformer_layers."):
        return key.replace("action_decoder.transformer_layers.", "action_decoder.layers.")

    # Text embedding for no text: different name in Python vs Rust
    if key.startswith("text_embedding_for_no_text_input"):
        return key.replace("text_embedding_for_no_text_input", "text_embedding_for_no_text")

    # Everything else maps directly (position embeddings, action embeddings,
    # action logits, text_embed_mlp, action_decoder.pos_tokens, etc.)
    return key


def convert_checkpoint(
    checkpoint_path: str,
    output_path: str,
    strip_prefix: str = "bc_transformer.",
    print_keys: bool = False,
) -> None:
    """Convert a Lightning checkpoint to PyTorch format with Burn-compatible keys.

    Args:
        checkpoint_path: Path to the .ckpt file.
        output_path: Path for the output .pt file.
        strip_prefix: Prefix to strip from state_dict keys.
        print_keys: If True, print all tensor names and shapes.
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Extract state_dict from Lightning checkpoint
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    new_state_dict = {}
    skipped = []

    for key, tensor in state_dict.items():
        # Strip Lightning module prefix
        new_key = key
        if strip_prefix and new_key.startswith(strip_prefix):
            new_key = new_key[len(strip_prefix):]

        # Skip BatchNorm num_batches_tracked (not needed for inference)
        if "num_batches_tracked" in new_key:
            skipped.append(f"{new_key} (num_batches_tracked)")
            continue

        # Skip non-tensor values
        if not isinstance(tensor, torch.Tensor):
            skipped.append(f"{new_key} (not a tensor)")
            continue

        # Convert to float32 for compatibility
        if tensor.dtype in (torch.float16, torch.bfloat16):
            tensor = tensor.float()
        elif tensor.dtype not in (torch.float32,):
            tensor = tensor.float()

        # Remap key to Burn module path
        try:
            burn_key = remap_key(new_key)
        except ValueError as e:
            print(f"WARNING: {e}, skipping key: {new_key}")
            skipped.append(f"{new_key} (unmapped)")
            continue

        if print_keys:
            if burn_key != new_key:
                print(f"  {new_key} -> {burn_key}: {list(tensor.shape)}")
            else:
                print(f"  {burn_key}: {list(tensor.shape)}")

        new_state_dict[burn_key] = tensor

    # Save as PyTorch file (.pt)
    print(f"\nSaving {len(new_state_dict)} tensors to: {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_state_dict, output_path)

    if skipped:
        print(f"\nSkipped {len(skipped)} keys:")
        for key in skipped:
            print(f"  {key}")

    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Lightning checkpoint to PyTorch format for Burn RS"
    )
    parser.add_argument(
        "--checkpoint", "-c", required=True, help="Path to .ckpt file"
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Output .pt path"
    )
    parser.add_argument(
        "--strip-prefix",
        default="bc_transformer.",
        help="Prefix to strip from keys (default: 'bc_transformer.')",
    )
    parser.add_argument(
        "--print-keys", action="store_true", help="Print all tensor names and remapping"
    )
    args = parser.parse_args()

    if not Path(args.checkpoint).exists():
        print(f"Error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    convert_checkpoint(
        args.checkpoint,
        args.output,
        strip_prefix=args.strip_prefix,
        print_keys=args.print_keys,
    )


if __name__ == "__main__":
    main()
