//! Self-Attention with Grouped Query Attention (GQA) and RoPE.

use super::rms_norm::{RmsNorm, RmsNormConfig};
use super::rope::{RopeConfig, RotaryPositionalEmbeddings};
use crate::kv_cache::KVCacheState;
use burn::module::{Ignored, Module};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// Self-Attention configuration.
#[derive(Config, Debug)]
pub struct SelfAttentionConfig {
    /// Embedding dimension
    pub embed_dim: usize,
    /// Number of query heads
    pub n_q_head: usize,
    /// Number of key-value heads
    pub n_kv_head: usize,
    /// Maximum sequence length for RoPE cache
    #[config(default = 4096)]
    pub max_seq_len: usize,
    /// RoPE base frequency
    #[config(default = 10000)]
    pub rope_base: usize,
    /// RMSNorm epsilon
    #[config(default = 1e-6)]
    pub rms_norm_eps: f64,
    /// Whether this is causal attention
    #[config(default = true)]
    pub is_causal: bool,
    /// Number of KV sink tokens (always attendable)
    #[config(default = 0)]
    pub n_kv_sink_tokens: usize,
}

impl SelfAttentionConfig {
    /// Head dimension.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.n_q_head
    }

    /// KV embedding dimension.
    pub fn kv_embed_dim(&self) -> usize {
        self.head_dim() * self.n_kv_head
    }
}

/// Self-Attention with GQA and RoPE.
#[derive(Module, Debug)]
pub struct SelfAttention<B: Backend> {
    /// Combined QKV projection
    pub c_attn: Linear<B>,
    /// Query RMSNorm
    pub q_norm: RmsNorm<B>,
    /// Key RMSNorm
    pub k_norm: RmsNorm<B>,
    /// Output projection
    pub c_proj: Linear<B>,
    /// Rotary positional embeddings (Ignored: not in checkpoint, recomputed from config)
    pub rope: Ignored<RotaryPositionalEmbeddings>,
    /// Number of query heads
    pub n_q_head: usize,
    /// Number of key-value heads
    pub n_kv_head: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Whether using grouped query attention
    pub grouped_qa: bool,
    /// Whether this is causal attention
    pub is_causal: bool,
}

impl SelfAttentionConfig {
    /// Initialize the self-attention module.
    pub fn init<B: Backend>(&self, device: &B::Device) -> SelfAttention<B> {
        let head_dim = self.head_dim();
        let kv_embed_dim = self.kv_embed_dim();

        // c_attn projects to Q, K, V combined
        // Q: embed_dim, K: kv_embed_dim, V: kv_embed_dim
        let attn_out_dim = self.embed_dim + 2 * kv_embed_dim;
        let c_attn = LinearConfig::new(self.embed_dim, attn_out_dim)
            .with_bias(false)
            .init(device);

        // QK norms
        let q_norm = RmsNormConfig::new(head_dim)
            .with_eps(self.rms_norm_eps)
            .init::<B>(device);
        let k_norm = RmsNormConfig::new(head_dim)
            .with_eps(self.rms_norm_eps)
            .init::<B>(device);

        // Output projection
        let c_proj = LinearConfig::new(self.embed_dim, self.embed_dim)
            .with_bias(false)
            .init(device);

        // RoPE
        let rope = RopeConfig::new(head_dim)
            .with_max_seq_len(self.max_seq_len)
            .with_base(self.rope_base)
            .init();

        SelfAttention {
            c_attn,
            q_norm,
            k_norm,
            c_proj,
            rope: Ignored(rope),
            n_q_head: self.n_q_head,
            n_kv_head: self.n_kv_head,
            head_dim,
            grouped_qa: self.n_q_head != self.n_kv_head,
            is_causal: self.is_causal,
        }
    }
}

impl<B: Backend> SelfAttention<B> {
    /// Forward pass for self-attention.
    ///
    /// # Arguments
    /// * `x` - Input tensor: [batch, seq_len, embed_dim]
    /// * `input_pos` - Optional position indices for RoPE
    /// * `kv_cache` - Optional KV cache state for incremental decoding
    ///
    /// # Returns
    /// * Output tensor: [batch, seq_len, embed_dim]
    /// * Updated KV cache state (if cache was provided)
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        input_pos: Option<Tensor<B, 1, Int>>,
        kv_cache: Option<&KVCacheState<B>>,
    ) -> (Tensor<B, 3>, Option<(Tensor<B, 4>, Tensor<B, 4>)>) {
        let [batch, seq_len, _embed_dim] = x.dims();
        let kv_embed_dim = self.head_dim * self.n_kv_head;

        // Project to QKV
        let qkv = self.c_attn.forward(x);

        // Split into Q, K, V
        let q = qkv.clone().slice([0..batch, 0..seq_len, 0..self.n_q_head * self.head_dim]);
        let k = qkv.clone().slice([
            0..batch,
            0..seq_len,
            self.n_q_head * self.head_dim..self.n_q_head * self.head_dim + kv_embed_dim,
        ]);
        let v = qkv.slice([
            0..batch,
            0..seq_len,
            self.n_q_head * self.head_dim + kv_embed_dim
                ..self.n_q_head * self.head_dim + 2 * kv_embed_dim,
        ]);

        // Reshape for multi-head attention: [batch, seq_len, n_heads, head_dim]
        let q = q.reshape([batch, seq_len, self.n_q_head, self.head_dim]);
        let k = k.reshape([batch, seq_len, self.n_kv_head, self.head_dim]);
        let v = v.reshape([batch, seq_len, self.n_kv_head, self.head_dim]);

        // Apply QK norms (reshape for norm, then back)
        let q = self.apply_head_norm(&self.q_norm, q);
        let k = self.apply_head_norm(&self.k_norm, k);

        // Apply RoPE
        let q = self.rope.forward(q, input_pos.clone());
        let k = self.rope.forward(k, input_pos);

        // Transpose for attention: [batch, n_heads, seq_len, head_dim]
        let q = q.swap_dims(1, 2);
        let mut k = k.swap_dims(1, 2);
        let mut v = v.swap_dims(1, 2);

        // Handle KV cache
        let new_kv = if let Some(cache) = kv_cache {
            k = Tensor::cat(vec![cache.k_cache.clone(), k], 2);
            v = Tensor::cat(vec![cache.v_cache.clone(), v], 2);
            Some((k.clone(), v.clone()))
        } else {
            None
        };

        // Grouped Query Attention: expand K/V heads to match Q heads
        let (k, v) = if self.grouped_qa {
            let repeat_factor = self.n_q_head / self.n_kv_head;
            let k = self.repeat_kv(k, repeat_factor);
            let v = self.repeat_kv(v, repeat_factor);
            (k, v)
        } else {
            (k, v)
        };

        // Scaled dot-product attention
        let attn_out = self.scaled_dot_product_attention(q, k, v);

        // Transpose back and reshape: [batch, seq_len, embed_dim]
        let attn_out = attn_out.swap_dims(1, 2);
        let attn_out = attn_out.reshape([batch, seq_len, self.n_q_head * self.head_dim]);

        // Output projection
        let output = self.c_proj.forward(attn_out);

        (output, new_kv)
    }

    /// Apply RMSNorm to each head independently.
    fn apply_head_norm(&self, norm: &RmsNorm<B>, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let [batch, seq_len, n_heads, head_dim] = x.dims();
        // Reshape to [batch * seq_len * n_heads, head_dim] for norm
        let x = x.reshape([batch * seq_len * n_heads, head_dim]);
        let x = norm.forward(x);
        x.reshape([batch, seq_len, n_heads, head_dim])
    }

    /// Repeat KV heads for grouped query attention.
    fn repeat_kv(&self, x: Tensor<B, 4>, repeat_factor: usize) -> Tensor<B, 4> {
        if repeat_factor == 1 {
            return x;
        }
        let [batch, n_kv_heads, seq_len, head_dim] = x.dims();
        // Expand and reshape to repeat heads
        let x: Tensor<B, 5> = x.unsqueeze_dim::<5>(2);
        let x = x.repeat_dim(2, repeat_factor);
        x.reshape([batch, n_kv_heads * repeat_factor, seq_len, head_dim])
    }

    /// Scaled dot-product attention.
    fn scaled_dot_product_attention(
        &self,
        q: Tensor<B, 4>,
        k: Tensor<B, 4>,
        v: Tensor<B, 4>,
    ) -> Tensor<B, 4> {
        let scale = (self.head_dim as f64).sqrt().recip();

        // Q @ K^T
        let attn_weights = q.matmul(k.swap_dims(2, 3)) * scale;

        // Apply causal mask if needed
        let attn_weights = if self.is_causal {
            self.apply_causal_mask(attn_weights)
        } else {
            attn_weights
        };

        // Softmax
        let attn_weights = burn::tensor::activation::softmax(attn_weights, 3);

        // Attention @ V
        attn_weights.matmul(v)
    }

    /// Apply causal attention mask.
    fn apply_causal_mask(&self, attn_weights: Tensor<B, 4>) -> Tensor<B, 4> {
        let [_batch, _n_heads, q_len, kv_len] = attn_weights.dims();
        let device = attn_weights.device();

        // Create causal mask: positions can only attend to previous positions
        // mask[i, j] = 1 if j <= i + (kv_len - q_len), else 0
        let offset = kv_len as i64 - q_len as i64;

        // Create mask tensor
        let mut mask_data = vec![0.0f32; q_len * kv_len];
        for i in 0..q_len {
            for j in 0..kv_len {
                if j as i64 <= i as i64 + offset {
                    mask_data[i * kv_len + j] = 0.0;
                } else {
                    mask_data[i * kv_len + j] = f32::NEG_INFINITY;
                }
            }
        }

        let mask = Tensor::<B, 2>::from_floats(
            mask_data.as_slice(),
            &device,
        )
        .reshape([q_len, kv_len]);

        // Broadcast mask: [q_len, kv_len] -> [1, 1, q_len, kv_len]
        let mask: Tensor<B, 4> = mask.unsqueeze_dim::<3>(0).unsqueeze_dim::<4>(0);

        attn_weights + mask
    }
}
