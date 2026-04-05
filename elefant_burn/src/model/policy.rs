//! Full PolicyCausalTransformer implementation.

use super::action_decoder::{ActionDecoder, ActionDecoderConfig};
use super::conv_tokenizer::{ConvTokenizer, ConvTokenizerConfig};
use super::transformer::{Transformer, TransformerConfig};
use crate::config::PolicyTransformerConfig;
use crate::kv_cache::{KVCacheState, RollingStepKVCache, RollingStepKVCacheConfig};
use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// PolicyCausalTransformer - Full policy model.
#[derive(Module, Debug)]
pub struct PolicyCausalTransformer<B: Backend> {
    // Image tokenization
    pub image_tokenizer: ConvTokenizer<B>,

    // Text embedding projection
    pub text_embed_mlp: Linear<B>,
    pub text_embedding_for_no_text: Param<Tensor<B, 3>>,

    // Positional embeddings
    pub img_pos_tokens: Param<Tensor<B, 3>>,
    pub text_pos_tokens: Param<Tensor<B, 3>>,
    pub thinking_pos_tokens: Param<Tensor<B, 3>>,
    pub action_out_token: Param<Tensor<B, 3>>,
    pub action_pos_tokens: Param<Tensor<B, 3>>,

    // Main transformer
    pub transformer: Transformer<B>,

    // Action decoder
    pub action_decoder: ActionDecoder<B>,

    // Action embeddings
    pub key_action_embedding: Embedding<B>,
    pub mouse_button_embedding: Embedding<B>,
    pub mouse_delta_x_embedding: Embedding<B>,
    pub mouse_delta_y_embedding: Embedding<B>,

    // Action output projections
    pub keyboard_out_logits: Linear<B>,
    pub mouse_button_out_logits: Linear<B>,
    pub mouse_delta_x_out_logits: Linear<B>,
    pub mouse_delta_y_out_logits: Linear<B>,

    // Configuration stored as plain values (not Module fields)
    pub n_img_tokens: usize,
    pub n_thinking_tokens: usize,
    pub n_action_tokens: usize,
    pub text_token_size: usize,
    pub embed_dim: usize,
}

impl PolicyTransformerConfig {
    /// Initialize the PolicyCausalTransformer from config.
    pub fn init_model<B: Backend>(
        &self,
        device: &B::Device,
    ) -> PolicyCausalTransformer<B> {
        let embed_dim = self.transformer.embed_dim;

        // Image tokenizer
        let image_tokenizer = ConvTokenizerConfig::new()
            .with_num_tokens(self.conv_tokenizer.num_tokens)
            .with_embed_dim(embed_dim)
            .with_frame_height(self.conv_tokenizer.frame_height)
            .with_frame_width(self.conv_tokenizer.frame_width)
            .init::<B>(device);

        // Text embedding projection (bias=False in PyTorch)
        let text_embed_mlp =
            LinearConfig::new(self.text_tokenizer.text_embed_dim, embed_dim)
                .with_bias(false)
                .init(device);
        let text_embedding_for_no_text = Param::from_tensor(Tensor::zeros(
            [1, self.text_tokenizer.text_token_size, embed_dim],
            device,
        ));

        // Positional embeddings
        let n_img_tokens = self.n_img_tokens();
        let img_pos_tokens =
            Param::from_tensor(Tensor::zeros([1, n_img_tokens, embed_dim], device));
        let text_pos_tokens = Param::from_tensor(Tensor::zeros(
            [1, self.text_tokenizer.text_token_size, embed_dim],
            device,
        ));
        let thinking_pos_tokens = Param::from_tensor(Tensor::zeros(
            [1, self.n_thinking_tokens, embed_dim],
            device,
        ));
        let action_out_token = Param::from_tensor(Tensor::zeros([1, 1, embed_dim], device));
        let action_pos_tokens = Param::from_tensor(Tensor::zeros(
            [1, self.action_decoder.n_action_tokens, embed_dim],
            device,
        ));

        // Main transformer
        let transformer = TransformerConfig::new(
            self.transformer.n_transformer_layers,
            embed_dim,
            self.transformer.n_q_head,
            self.transformer.n_kv_head,
        )
        .init::<B>(device);

        // Action decoder
        let action_decoder = ActionDecoderConfig::new()
            .with_n_layers(self.action_decoder.n_layers)
            .with_embed_dim(embed_dim)
            .with_n_action_tokens(self.action_decoder.n_action_tokens)
            .init::<B>(device);

        // Action embeddings (from action_vocab config)
        let av = &self.action_vocab;
        let key_action_embedding =
            EmbeddingConfig::new(av.n_keyboard_actions, embed_dim).init(device);
        let mouse_button_embedding =
            EmbeddingConfig::new(av.n_mouse_buttons, embed_dim).init(device);
        let mouse_delta_x_embedding =
            EmbeddingConfig::new(av.n_mouse_x_bins, embed_dim).init(device);
        let mouse_delta_y_embedding =
            EmbeddingConfig::new(av.n_mouse_y_bins, embed_dim).init(device);

        // Action output projections (bias=True by default, matching PyTorch nn.Linear)
        let keyboard_out_logits =
            LinearConfig::new(embed_dim, av.n_keyboard_actions).init(device);
        let mouse_button_out_logits =
            LinearConfig::new(embed_dim, av.n_mouse_buttons).init(device);
        let mouse_delta_x_out_logits =
            LinearConfig::new(embed_dim, av.n_mouse_x_bins).init(device);
        let mouse_delta_y_out_logits =
            LinearConfig::new(embed_dim, av.n_mouse_y_bins).init(device);

        PolicyCausalTransformer {
            image_tokenizer,
            text_embed_mlp,
            text_embedding_for_no_text,
            img_pos_tokens,
            text_pos_tokens,
            thinking_pos_tokens,
            action_out_token,
            action_pos_tokens,
            transformer,
            action_decoder,
            key_action_embedding,
            mouse_button_embedding,
            mouse_delta_x_embedding,
            mouse_delta_y_embedding,
            keyboard_out_logits,
            mouse_button_out_logits,
            mouse_delta_x_out_logits,
            mouse_delta_y_out_logits,
            n_img_tokens,
            n_thinking_tokens: self.n_thinking_tokens,
            n_action_tokens: self.action_decoder.n_action_tokens,
            text_token_size: self.text_tokenizer.text_token_size,
            embed_dim,
        }
    }
}

impl<B: Backend> PolicyCausalTransformer<B> {
    /// Tokens per step.
    pub fn tokens_per_step(&self) -> usize {
        self.text_token_size + self.n_img_tokens + self.n_thinking_tokens + 1 + self.n_action_tokens
    }

    /// Create KV cache config for this model.
    pub fn kv_cache_config(&self, max_steps: usize, n_kv_head: usize) -> RollingStepKVCacheConfig {
        let head_dim = self.embed_dim / n_kv_head;
        RollingStepKVCacheConfig {
            step_size: self.tokens_per_step(),
            max_steps,
            num_kv_heads: n_kv_head,
            embed_size_per_head: head_dim,
        }
    }

    /// Initialize KV cache states for all transformer layers.
    pub fn init_kv_cache_states(
        &self,
        batch_size: usize,
        n_layers: usize,
        config: &RollingStepKVCacheConfig,
        device: &B::Device,
    ) -> Vec<KVCacheState<B>> {
        let cache = RollingStepKVCache::new(config.clone());
        (0..n_layers)
            .map(|_| cache.init_state(batch_size, device))
            .collect()
    }

    /// Online forward pass for streaming inference.
    pub fn online_forward(
        &self,
        img: Tensor<B, 5>,
        text_embed: Tensor<B, 3>,
        idx: usize,
        kv_cache_states: &[KVCacheState<B>],
        _should_grow_cache: bool,
        device: &B::Device,
    ) -> (Vec<Tensor<B, 2>>, usize, Vec<KVCacheState<B>>) {
        // Tokenize image: [1, 1, n_img_tokens, embed_dim] -> squeeze to [1, n_img_tokens, embed_dim]
        let img_tokens = self.image_tokenizer.forward(img);
        let [b, _t, n_tok, dim] = img_tokens.dims();
        let img_tokens = img_tokens.reshape([b, n_tok, dim]);

        // Add positional embeddings
        let img_tokens_with_pos = img_tokens + self.img_pos_tokens.val();

        // Process text embedding
        let text_embed = self.text_embed_mlp.forward(text_embed);
        let text_embed_with_pos = text_embed + self.text_pos_tokens.val();

        // Build input sequence
        let thinking_tokens = self.thinking_pos_tokens.val();
        let action_out = self.action_out_token.val();
        let dummy_actions = Tensor::zeros([1, self.n_action_tokens, self.embed_dim], device);

        let x = Tensor::cat(
            vec![
                text_embed_with_pos,
                img_tokens_with_pos,
                thinking_tokens,
                action_out,
                dummy_actions,
            ],
            1,
        );

        // Compute input positions
        let step_size = self.tokens_per_step();
        let positions: Vec<i64> = (idx..idx + step_size).map(|i| i as i64).collect();
        let input_pos = Tensor::<B, 1, Int>::from_ints(positions.as_slice(), device);

        // Forward through transformer
        let (y, new_kvs) =
            self.transformer
                .forward(x, Some(input_pos), Some(kv_cache_states));

        // Extract action output token
        let action_out_pos = self.text_token_size + self.n_img_tokens + self.n_thinking_tokens;
        let action_token_out =
            y.slice([0..1, action_out_pos..action_out_pos + 1, 0..self.embed_dim]);

        // Autoregressive action sampling
        let action_outputs = self.action_decoder.autoregressive_forward(
            action_token_out,
            |_hidden, _action_idx| Tensor::zeros([1, 1, self.embed_dim], device),
            device,
        );

        // Convert to action logits
        let action_logits: Vec<Tensor<B, 2>> = action_outputs
            .iter()
            .enumerate()
            .map(|(i, hidden)| {
                let [hb, _hs, hd] = hidden.dims();
                let h = hidden.clone().reshape([hb, hd]);
                match i {
                    0..=3 => self.keyboard_out_logits.forward(h),
                    4..=5 => self.mouse_button_out_logits.forward(h),
                    6 => self.mouse_delta_x_out_logits.forward(h),
                    7 => self.mouse_delta_y_out_logits.forward(h),
                    _ => self.keyboard_out_logits.forward(h),
                }
            })
            .collect();

        // Build new KV cache states
        let new_kv_states: Vec<KVCacheState<B>> = new_kvs
            .into_iter()
            .map(|(k, v)| KVCacheState {
                k_cache: k,
                v_cache: v,
            })
            .collect();

        let next_idx = idx + step_size;
        (action_logits, next_idx, new_kv_states)
    }
}
