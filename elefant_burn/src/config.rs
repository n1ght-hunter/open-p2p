//! Model configuration structs for the policy transformer.

use serde::{Deserialize, Serialize};

/// Configuration for the core transformer architecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    /// Number of transformer layers (22 for 1200M model)
    pub n_transformer_layers: usize,
    /// Embedding dimension (2048 for 1200M model)
    pub embed_dim: usize,
    /// Number of query heads (16 for 1200M model)
    pub n_q_head: usize,
    /// Number of key-value heads (16 for 1200M model)
    pub n_kv_head: usize,
    /// RoPE base frequency
    pub rope_base: usize,
    /// Epsilon for RMSNorm
    pub rms_norm_eps: f32,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            n_transformer_layers: 22,
            embed_dim: 2048,
            n_q_head: 16,
            n_kv_head: 16,
            rope_base: 10000,
            rms_norm_eps: 1e-6,
        }
    }
}

impl TransformerConfig {
    /// Head dimension (embed_dim / n_q_head)
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.n_q_head
    }

    /// KV embedding dimension (head_dim * n_kv_head)
    pub fn kv_embed_dim(&self) -> usize {
        self.head_dim() * self.n_kv_head
    }

    /// SwiGLU hidden dimension: ((2 * 4 * dim / 3 + 7) / 8) * 8
    pub fn ffn_hidden_dim(&self) -> usize {
        let hidden_raw = 2 * 4 * self.embed_dim / 3;
        ((hidden_raw + 7) / 8) * 8
    }
}

/// Configuration for the action decoder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionDecoderConfig {
    /// Number of decoder layers (default 3)
    pub n_layers: usize,
    /// Embedding dimension
    pub embed_dim: usize,
    /// Number of action tokens (8: 4 keys + 2 mouse buttons + 2 mouse delta)
    pub n_action_tokens: usize,
}

impl Default for ActionDecoderConfig {
    fn default() -> Self {
        Self {
            n_layers: 3,
            embed_dim: 2048,
            n_action_tokens: 8,
        }
    }
}

/// Configuration for the image tokenizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvTokenizerConfig {
    /// Number of output tokens per image
    pub num_tokens: usize,
    /// Input frame height
    pub frame_height: usize,
    /// Input frame width
    pub frame_width: usize,
}

impl Default for ConvTokenizerConfig {
    fn default() -> Self {
        Self {
            num_tokens: 1,
            frame_height: 192,
            frame_width: 192,
        }
    }
}

/// Configuration for text tokenization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextTokenizerConfig {
    /// Text tokenizer name (e.g., "gemma")
    pub tokenizer_name: String,
    /// Text embedding dimension from the tokenizer model
    pub text_embed_dim: usize,
    /// Number of text tokens
    pub text_token_size: usize,
}

impl Default for TextTokenizerConfig {
    fn default() -> Self {
        Self {
            tokenizer_name: "gemma".to_string(),
            text_embed_dim: 768,
            text_token_size: 1,
        }
    }
}

/// Action vocabulary configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionVocabConfig {
    /// Number of keyboard key choices
    pub n_keyboard_actions: usize,
    /// Number of mouse button choices
    pub n_mouse_buttons: usize,
    /// Number of mouse X delta bins
    pub n_mouse_x_bins: usize,
    /// Number of mouse Y delta bins
    pub n_mouse_y_bins: usize,
}

impl Default for ActionVocabConfig {
    fn default() -> Self {
        Self {
            n_keyboard_actions: 20,
            n_mouse_buttons: 4,
            n_mouse_x_bins: 23,
            n_mouse_y_bins: 17,
        }
    }
}

/// Configuration for the rolling KV cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KVCacheConfig {
    /// Maximum number of timesteps to keep in cache
    pub max_steps: usize,
    /// Attention history length per layer
    pub attention_history_len: Vec<usize>,
    /// Number of KV sink tokens (always attendable)
    pub n_kv_sink_tokens: usize,
    /// Block size for attention masking
    pub mask_block_size: usize,
}

impl Default for KVCacheConfig {
    fn default() -> Self {
        Self {
            max_steps: 200,
            attention_history_len: vec![200; 22],
            n_kv_sink_tokens: 0,
            mask_block_size: 128,
        }
    }
}

/// Full configuration for the PolicyCausalTransformer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyTransformerConfig {
    /// Core transformer configuration
    pub transformer: TransformerConfig,
    /// Action decoder configuration
    pub action_decoder: ActionDecoderConfig,
    /// Image tokenizer configuration
    pub conv_tokenizer: ConvTokenizerConfig,
    /// Text tokenizer configuration
    pub text_tokenizer: TextTokenizerConfig,
    /// KV cache configuration
    pub kv_cache: KVCacheConfig,
    /// Action vocabulary configuration
    pub action_vocab: ActionVocabConfig,
    /// Number of thinking tokens
    pub n_thinking_tokens: usize,
    /// Maximum sequence timesteps
    pub n_seq_timesteps: usize,
}

impl Default for PolicyTransformerConfig {
    fn default() -> Self {
        Self {
            transformer: TransformerConfig::default(),
            action_decoder: ActionDecoderConfig::default(),
            conv_tokenizer: ConvTokenizerConfig::default(),
            text_tokenizer: TextTokenizerConfig::default(),
            kv_cache: KVCacheConfig::default(),
            action_vocab: ActionVocabConfig::default(),
            n_thinking_tokens: 1,
            n_seq_timesteps: 200,
        }
    }
}

impl PolicyTransformerConfig {
    /// Load configuration from a YAML file.
    pub fn from_yaml(path: &str) -> Result<Self, anyhow::Error> {
        let contents = std::fs::read_to_string(path)?;
        let config: Self = serde_yaml::from_str(&contents)?;
        Ok(config)
    }

    /// Number of image tokens per frame
    pub fn n_img_tokens(&self) -> usize {
        self.conv_tokenizer.num_tokens
    }

    /// Tokens per step: text + img + thinking + action_out + actions
    pub fn tokens_per_step(&self) -> usize {
        self.text_tokenizer.text_token_size
            + self.n_img_tokens()
            + self.n_thinking_tokens
            + 1 // action_out token
            + self.action_decoder.n_action_tokens
    }
}
