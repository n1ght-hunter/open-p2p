//! Inference pipeline for policy transformer.

use crate::config::PolicyTransformerConfig;
use crate::kv_cache::{KVCacheState, RollingStepKVCache};
use crate::model::policy::PolicyCausalTransformer;
use crate::text_tokenizer::TextTokenizer;
use burn::tensor::{backend::Backend, Tensor};

/// Action output from the model.
#[derive(Debug, Clone)]
pub struct StructuredAction {
    /// Pressed keyboard keys (up to 4)
    pub keys: Vec<String>,
    /// Pressed mouse buttons (up to 2)
    pub mouse_buttons: Vec<String>,
    /// Mouse delta X
    pub mouse_delta_x: i32,
    /// Mouse delta Y
    pub mouse_delta_y: i32,
}

impl Default for StructuredAction {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            mouse_buttons: Vec::new(),
            mouse_delta_x: 0,
            mouse_delta_y: 0,
        }
    }
}

/// Inference state for streaming inference.
pub struct InferenceState<B: Backend> {
    /// The policy model
    model: PolicyCausalTransformer<B>,
    /// KV cache states for each transformer layer
    kv_cache_states: Vec<KVCacheState<B>>,
    /// KV cache manager
    kv_cache: RollingStepKVCache,
    /// Current position index
    current_idx: usize,
    /// Maximum RoPE position before wraparound
    max_rope_idx: usize,
    /// Text tokenizer
    text_tokenizer: Option<TextTokenizer>,
    /// Device
    device: B::Device,
    /// Configuration
    config: PolicyTransformerConfig,
}

impl<B: Backend> InferenceState<B> {
    /// Create a new inference state.
    pub fn new(
        model: PolicyCausalTransformer<B>,
        config: PolicyTransformerConfig,
        device: B::Device,
    ) -> Self {
        let n_layers = config.transformer.n_transformer_layers;
        let n_kv_head = config.transformer.n_kv_head;
        let max_steps = config.kv_cache.max_steps;

        let kv_cache_config = model.kv_cache_config(max_steps, n_kv_head);
        let kv_cache = RollingStepKVCache::new(kv_cache_config.clone());
        let kv_cache_states = model.init_kv_cache_states(1, n_layers, &kv_cache_config, &device);

        // Max RoPE index before wraparound (e.g., 20 * 60 * 60 = 72000 for 20 hours at 60fps)
        let max_rope_idx = 20 * 60 * 60 * model.tokens_per_step();

        Self {
            model,
            kv_cache_states,
            kv_cache,
            current_idx: 0,
            max_rope_idx,
            text_tokenizer: None,
            device,
            config,
        }
    }

    /// Set the text tokenizer.
    pub fn with_text_tokenizer(mut self, tokenizer: TextTokenizer) -> Self {
        self.text_tokenizer = Some(tokenizer);
        self
    }

    /// Reset the inference state (clear KV cache).
    pub fn reset(&mut self) {
        let n_layers = self.config.transformer.n_transformer_layers;
        let kv_cache_config = self.model.kv_cache_config(
            self.config.kv_cache.max_steps,
            self.config.transformer.n_kv_head,
        );
        self.kv_cache_states =
            self.model
                .init_kv_cache_states(1, n_layers, &kv_cache_config, &self.device);
        self.current_idx = 0;
    }

    /// Get an action for a single frame.
    ///
    /// # Arguments
    /// * `frame` - RGB frame as bytes [H, W, 3]
    /// * `height` - Frame height
    /// * `width` - Frame width
    /// * `text` - Optional text instruction
    ///
    /// # Returns
    /// Predicted action.
    pub fn get_action(
        &mut self,
        frame: &[u8],
        height: usize,
        width: usize,
        text: Option<&str>,
    ) -> StructuredAction {
        // Convert frame to tensor [1, 1, 3, H, W]
        let frame_tensor = self.preprocess_frame(frame, height, width);

        // Get text embedding
        let text_embed = self.get_text_embedding(text);

        // Determine if we should grow or roll the cache
        let current_cache_len = self.kv_cache_states.first().map_or(0, |s| s.seq_len());
        let should_grow = current_cache_len < self.kv_cache.max_seq_len;

        // Run inference
        let (action_logits, next_idx, new_kv_states) = self.model.online_forward(
            frame_tensor,
            text_embed,
            self.current_idx,
            &self.kv_cache_states,
            should_grow,
            &self.device,
        );

        // Update state
        self.kv_cache_states = new_kv_states;
        self.current_idx = next_idx;

        // Handle RoPE wraparound
        if self.current_idx >= self.max_rope_idx {
            self.current_idx = 0;
        }

        // Decode action from logits
        self.decode_action(&action_logits)
    }

    /// Preprocess frame bytes to tensor.
    fn preprocess_frame(&self, frame: &[u8], height: usize, width: usize) -> Tensor<B, 5> {
        // Normalize to [0, 1] and convert to [1, 1, 3, H, W]
        let frame_f32: Vec<f32> = frame.iter().map(|&b| b as f32 / 255.0).collect();

        // Reshape from HWC to CHW
        let mut chw_data = vec![0.0f32; 3 * height * width];
        for h in 0..height {
            for w in 0..width {
                for c in 0..3 {
                    let hwc_idx = (h * width + w) * 3 + c;
                    let chw_idx = c * height * width + h * width + w;
                    chw_data[chw_idx] = frame_f32[hwc_idx];
                }
            }
        }

        Tensor::<B, 1>::from_floats(chw_data.as_slice(), &self.device)
            .reshape([1, 1, 3, height, width])
    }

    /// Get text embedding for optional text input.
    fn get_text_embedding(&self, _text: Option<&str>) -> Tensor<B, 3> {
        // Placeholder: return zeros for now
        // Real implementation would use the text tokenizer and embedding model
        let text_dim = self.config.text_tokenizer.text_embed_dim;
        let text_size = self.config.text_tokenizer.text_token_size;
        Tensor::zeros([1, text_size, text_dim], &self.device)
    }

    /// Decode action from logits.
    fn decode_action(&self, _action_logits: &[Tensor<B, 2>]) -> StructuredAction {
        // Placeholder: return empty action
        // Real implementation would sample from logits and decode
        StructuredAction::default()
    }
}
