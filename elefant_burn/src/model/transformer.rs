//! Transformer layer and full transformer implementation.

use super::attention::{SelfAttention, SelfAttentionConfig};
use super::ffn::{SwiGluFfn, SwiGluFfnConfig};
use super::rms_norm::{RmsNorm, RmsNormConfig};
use crate::kv_cache::KVCacheState;
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// Transformer layer configuration.
#[derive(Config, Debug)]
pub struct TransformerLayerConfig {
    /// Embedding dimension
    pub embed_dim: usize,
    /// Number of query heads
    pub n_q_head: usize,
    /// Number of key-value heads
    pub n_kv_head: usize,
    /// Maximum sequence length
    #[config(default = 4096)]
    pub max_seq_len: usize,
    /// RoPE base
    #[config(default = 10000)]
    pub rope_base: usize,
    /// RMSNorm epsilon
    #[config(default = 1e-5)]
    pub rms_norm_eps: f64,
    /// Whether causal attention
    #[config(default = true)]
    pub is_causal: bool,
}

/// Single transformer layer with self-attention and FFN.
#[derive(Module, Debug)]
pub struct TransformerLayer<B: Backend> {
    /// Pre-attention RMSNorm
    pub self_attention_norm: RmsNorm<B>,
    /// Self-attention
    pub self_attention: SelfAttention<B>,
    /// Pre-FFN RMSNorm
    pub ffn_norm: RmsNorm<B>,
    /// Feed-forward network
    pub ffn: SwiGluFfn<B>,
}

impl TransformerLayerConfig {
    /// Initialize a transformer layer.
    pub fn init<B: Backend>(&self, device: &B::Device) -> TransformerLayer<B> {
        let self_attention_norm = RmsNormConfig::new(self.embed_dim)
            .with_eps(self.rms_norm_eps)
            .init::<B>(device);

        let self_attention = SelfAttentionConfig::new(self.embed_dim, self.n_q_head, self.n_kv_head)
            .with_max_seq_len(self.max_seq_len)
            .with_rope_base(self.rope_base)
            .with_rms_norm_eps(self.rms_norm_eps)
            .with_is_causal(self.is_causal)
            .init::<B>(device);

        let ffn_norm = RmsNormConfig::new(self.embed_dim)
            .with_eps(self.rms_norm_eps)
            .init::<B>(device);

        let ffn = SwiGluFfnConfig::new(self.embed_dim).init::<B>(device);

        TransformerLayer {
            self_attention_norm,
            self_attention,
            ffn_norm,
            ffn,
        }
    }
}

impl<B: Backend> TransformerLayer<B> {
    /// Forward pass for transformer layer.
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        input_pos: Option<Tensor<B, 1, Int>>,
        kv_cache: Option<&KVCacheState<B>>,
    ) -> (Tensor<B, 3>, Option<(Tensor<B, 4>, Tensor<B, 4>)>) {
        // Self-attention with residual
        let h = self.self_attention_norm.forward(x.clone());
        let (attn_out, new_kv) = self.self_attention.forward(h, input_pos, kv_cache);
        let h2 = attn_out + x;

        // FFN with residual
        let mlp_inp = self.ffn_norm.forward(h2.clone());
        let ffn_out = self.ffn.forward(mlp_inp);
        let output = ffn_out + h2;

        (output, new_kv)
    }
}

/// Full transformer configuration.
#[derive(Config, Debug)]
pub struct TransformerConfig {
    /// Number of layers
    pub n_layers: usize,
    /// Embedding dimension
    pub embed_dim: usize,
    /// Number of query heads
    pub n_q_head: usize,
    /// Number of key-value heads
    pub n_kv_head: usize,
    /// Maximum sequence length
    #[config(default = 4096)]
    pub max_seq_len: usize,
    /// RoPE base
    #[config(default = 10000)]
    pub rope_base: usize,
    /// RMSNorm epsilon
    #[config(default = 1e-5)]
    pub rms_norm_eps: f64,
    /// Whether causal attention
    #[config(default = true)]
    pub is_causal: bool,
}

/// Full transformer with multiple layers.
#[derive(Module, Debug)]
pub struct Transformer<B: Backend> {
    /// Transformer layers
    pub layers: Vec<TransformerLayer<B>>,
}

impl TransformerConfig {
    /// Initialize the transformer.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Transformer<B> {
        let layer_config = TransformerLayerConfig::new(
            self.embed_dim,
            self.n_q_head,
            self.n_kv_head,
        )
        .with_max_seq_len(self.max_seq_len)
        .with_rope_base(self.rope_base)
        .with_rms_norm_eps(self.rms_norm_eps)
        .with_is_causal(self.is_causal);

        let layers = (0..self.n_layers)
            .map(|_| layer_config.init::<B>(device))
            .collect();

        Transformer { layers }
    }
}

impl<B: Backend> Transformer<B> {
    /// Forward pass through all layers.
    pub fn forward(
        &self,
        mut x: Tensor<B, 3>,
        input_pos: Option<Tensor<B, 1, Int>>,
        kv_caches: Option<&[KVCacheState<B>]>,
    ) -> (Tensor<B, 3>, Vec<(Tensor<B, 4>, Tensor<B, 4>)>) {
        let mut new_kvs = Vec::new();

        for (i, layer) in self.layers.iter().enumerate() {
            let kv_cache = kv_caches.and_then(|caches| caches.get(i));
            let (output, new_kv) = layer.forward(x, input_pos.clone(), kv_cache);
            x = output;
            if let Some(kv) = new_kv {
                new_kvs.push(kv);
            }
        }

        (x, new_kvs)
    }
}
