//! Action decoder for autoregressive action generation.

use super::transformer::{TransformerLayer, TransformerLayerConfig};
use crate::kv_cache::{AccumulatingKVCache, KVCacheState};
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// Action decoder configuration.
#[derive(Config, Debug)]
pub struct ActionDecoderConfig {
    /// Number of decoder layers
    #[config(default = 3)]
    pub n_layers: usize,
    /// Embedding dimension
    #[config(default = 2048)]
    pub embed_dim: usize,
    /// Number of query heads
    #[config(default = 8)]
    pub n_q_head: usize,
    /// Number of key-value heads
    #[config(default = 8)]
    pub n_kv_head: usize,
    /// Number of action token positions (includes start token; Python: get_seq_len() + 1 = 9)
    #[config(default = 9)]
    pub n_action_tokens: usize,
    /// Input action token dimension
    #[config(default = 2048)]
    pub input_action_token_dim: usize,
}

/// Action decoder for autoregressive action generation.
#[derive(Module, Debug)]
pub struct ActionDecoder<B: Backend> {
    /// Positional embeddings for action tokens
    pub pos_tokens: Param<Tensor<B, 2>>,
    /// Input projection
    pub input_proj: Linear<B>,
    /// Transformer layers
    pub layers: Vec<TransformerLayer<B>>,
    /// Number of action tokens
    pub n_action_tokens: usize,
    /// Embedding dimension
    pub embed_dim: usize,
    /// Number of KV heads (for cache creation)
    pub n_kv_head: usize,
    /// Head dimension (for cache creation)
    pub head_dim: usize,
}

impl ActionDecoderConfig {
    /// Initialize the action decoder.
    pub fn init<B: Backend>(&self, device: &B::Device) -> ActionDecoder<B> {
        // Positional embeddings for each action token position
        let pos_tokens = Param::from_tensor(Tensor::zeros(
            [self.n_action_tokens, self.embed_dim],
            device,
        ));

        // Input projection (matches Python: nn.Linear has bias=True by default)
        let input_proj = LinearConfig::new(self.input_action_token_dim, self.embed_dim)
            .with_bias(true)
            .init(device);

        // Transformer layers (causal)
        let layer_config =
            TransformerLayerConfig::new(self.embed_dim, self.n_q_head, self.n_kv_head)
                .with_is_causal(true);
        let layers = (0..self.n_layers)
            .map(|_| layer_config.init::<B>(device))
            .collect();

        let head_dim = self.embed_dim / self.n_q_head;

        ActionDecoder {
            pos_tokens,
            input_proj,
            layers,
            n_action_tokens: self.n_action_tokens,
            embed_dim: self.embed_dim,
            n_kv_head: self.n_kv_head,
            head_dim,
        }
    }
}

impl<B: Backend> ActionDecoder<B> {
    /// Create a KV cache manager for this decoder.
    fn kv_cache_manager(&self) -> AccumulatingKVCache {
        AccumulatingKVCache::new(self.n_kv_head, self.head_dim)
    }

    /// Initialize KV cache states for all layers.
    pub fn init_kv_caches(&self, batch_size: usize, device: &B::Device) -> Vec<KVCacheState<B>> {
        let kv_cache = self.kv_cache_manager();
        self.layers
            .iter()
            .map(|_| kv_cache.init_state(batch_size, device))
            .collect()
    }

    /// Forward pass through decoder layers.
    fn forward_layers(
        &self,
        x: Tensor<B, 3>,
        input_pos: Option<Tensor<B, 1, Int>>,
        kv_caches: &mut [KVCacheState<B>],
    ) -> Tensor<B, 3> {
        let kv_cache = self.kv_cache_manager();
        let mut out = x;
        for (i, layer) in self.layers.iter().enumerate() {
            let (y, new_kv) = layer.forward(out, input_pos.clone(), Some(&kv_caches[i]));
            out = y;
            if let Some((k, v)) = new_kv {
                // Update cache using accumulating strategy
                let (_, _, new_state) = kv_cache.update(&kv_caches[i], k, v);
                kv_caches[i] = new_state;
            }
        }
        out
    }

    /// Generate action tokens autoregressively.
    ///
    /// # Arguments
    /// * `action_out_token` - Initial token from main transformer: [batch, 1, embed_dim]
    /// * `action_sampler` - Callback to sample action and return embedding for next step
    /// * `device` - Device for tensors
    ///
    /// # Returns
    /// Vector of hidden states at each action position.
    pub fn autoregressive_forward<F>(
        &self,
        action_out_token: Tensor<B, 3>,
        action_sampler: F,
        device: &B::Device,
    ) -> Vec<Tensor<B, 3>>
    where
        F: Fn(Tensor<B, 3>, usize) -> Tensor<B, 3>,
    {
        let batch = action_out_token.dims()[0];
        let mut kv_caches = self.init_kv_caches(batch, device);
        let mut sampled_outputs = Vec::new();

        // Initial projection
        let mut y = self.input_proj.forward(action_out_token);

        // Add position embedding for token 0
        let pos_0 = self.pos_tokens.val().slice([0..1, 0..self.embed_dim]);
        y = y + pos_0.unsqueeze_dim(0);

        // First forward pass
        y = self.forward_layers(y, None, &mut kv_caches);
        sampled_outputs.push(y.clone());

        // Generate remaining action tokens
        for i in 0..(self.n_action_tokens - 1) {
            // Sample action and get embedding for next step
            let action_embedding = action_sampler(y.clone(), i);

            // Add position embedding for next token
            let pos_i = self
                .pos_tokens
                .val()
                .slice([i + 1..i + 2, 0..self.embed_dim]);
            let next_input = action_embedding + pos_i.unsqueeze_dim(0);

            // Forward with accumulated KV cache
            let current_pos = kv_caches[0].seq_len();
            let input_pos_data: Vec<i64> = vec![current_pos as i64];
            let input_pos = Tensor::<B, 1, Int>::from_ints(input_pos_data.as_slice(), device);

            y = self.forward_layers(next_input, Some(input_pos), &mut kv_caches);
            sampled_outputs.push(y.clone());
        }

        sampled_outputs
    }
}
