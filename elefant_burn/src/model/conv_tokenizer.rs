//! Image tokenizer using EfficientNetB0 features.

use super::efficient_net::{EfficientNetB0Features, EfficientNetB0FeaturesConfig};
use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// ConvTokenizer configuration.
#[derive(Config, Debug)]
pub struct ConvTokenizerConfig {
    /// Number of output tokens per image
    #[config(default = 1)]
    pub num_tokens: usize,
    /// Embedding dimension
    #[config(default = 2048)]
    pub embed_dim: usize,
    /// Input frame height
    #[config(default = 192)]
    pub frame_height: usize,
    /// Input frame width
    #[config(default = 192)]
    pub frame_width: usize,
}

impl ConvTokenizerConfig {
    /// Number of output features from EfficientNet for the given frame size.
    /// For 192x192 input: 112 channels * 12 * 12 = 16128
    pub fn n_output_features(&self) -> usize {
        // EfficientNetB0 has total stride of 16
        let out_h = self.frame_height / 16;
        let out_w = self.frame_width / 16;
        112 * out_h * out_w
    }
}

/// Image tokenizer using EfficientNetB0.
///
/// Extracts features from images using EfficientNetB0 and projects
/// them to token embeddings.
#[derive(Module, Debug)]
pub struct ConvTokenizer<B: Backend> {
    /// EfficientNetB0 feature extractor
    pub efficientnet: EfficientNetB0Features<B>,
    /// Linear projection to embed_dim * num_tokens
    pub mlp_linear: Linear<B>,
    /// Layer normalization
    pub mlp_layer_norm: LayerNorm<B>,
    /// Number of output tokens
    pub num_tokens: usize,
    /// Embedding dimension
    pub embed_dim: usize,
    /// Number of input features to linear layer
    pub n_output_features: usize,
}

impl ConvTokenizerConfig {
    /// Initialize the ConvTokenizer.
    pub fn init<B: Backend>(&self, device: &B::Device) -> ConvTokenizer<B> {
        let n_output_features = self.n_output_features();
        let output_dim = self.embed_dim * self.num_tokens;

        let efficientnet = EfficientNetB0FeaturesConfig::new().init::<B>(device);
        let mlp_linear = LinearConfig::new(n_output_features, output_dim).init(device);
        let mlp_layer_norm = LayerNormConfig::new(output_dim).init(device);

        ConvTokenizer {
            efficientnet,
            mlp_linear,
            mlp_layer_norm,
            num_tokens: self.num_tokens,
            embed_dim: self.embed_dim,
            n_output_features,
        }
    }
}

impl<B: Backend> ConvTokenizer<B> {
    /// Tokenize images.
    ///
    /// # Arguments
    /// * `x` - Input tensor: [batch, timesteps, 3, height, width]
    ///
    /// # Returns
    /// Token embeddings: [batch, timesteps, num_tokens, embed_dim]
    pub fn forward(&self, x: Tensor<B, 5>) -> Tensor<B, 4> {
        let [batch, timesteps, channels, height, width] = x.dims();

        // Flatten batch and timesteps
        let x = x.reshape([batch * timesteps, channels, height, width]);

        // Extract features
        let features = self.efficientnet.forward(x);

        // Flatten spatial dimensions: [batch * timesteps, 112, h, w] -> [batch * timesteps, 112 * h * w]
        let [bt, c, h, w] = features.dims();
        let features: Tensor<B, 2> = features.reshape([bt, c * h * w]);

        // Project to embedding space
        let y = self.mlp_linear.forward(features);
        let y = self.mlp_layer_norm.forward(y);

        // Reshape to [batch, timesteps, num_tokens, embed_dim]
        y.reshape([batch, timesteps, self.num_tokens, self.embed_dim])
    }
}
