//! Rotary Positional Embeddings (RoPE) implementation.
//!
//! Based on torchtune RoPE (MIT license).
//! Reference: https://arxiv.org/abs/2104.09864
//!
//! This struct stores cos/sin caches as plain `Vec<f32>` (not `Param<Tensor>`)
//! so that it can be wrapped in `Ignored<>` inside Module-derived structs.
//! RoPE tables are never in PyTorch checkpoints — they are always recomputed.

use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// RoPE configuration.
#[derive(Config, Debug)]
pub struct RopeConfig {
    /// Head dimension (embed_dim / num_heads)
    pub dim: usize,
    /// Maximum sequence length for caching
    #[config(default = 4096)]
    pub max_seq_len: usize,
    /// Base for geometric progression
    #[config(default = 10000)]
    pub base: usize,
}

/// Rotary Positional Embeddings.
///
/// Stores pre-computed cos/sin values as `Vec<f32>` so the struct is
/// `Send + Sync` and can be wrapped in `burn::module::Ignored<>`.
#[derive(Clone, Debug)]
pub struct RotaryPositionalEmbeddings {
    /// Cached cos values, row-major [max_seq_len, half_dim]
    pub cos_data: Vec<f32>,
    /// Cached sin values, row-major [max_seq_len, half_dim]
    pub sin_data: Vec<f32>,
    /// Head dimension
    pub dim: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Base frequency
    pub base: usize,
}

impl RopeConfig {
    /// Initialize RoPE with pre-computed cache.
    pub fn init(&self) -> RotaryPositionalEmbeddings {
        let half_dim = self.dim / 2;

        // Compute theta: 1.0 / (base^(2i/dim)) for i in 0..dim//2
        let theta: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / (self.base as f32).powf((2 * i) as f32 / self.dim as f32))
            .collect();

        // Pre-compute cos/sin for all positions
        let total = self.max_seq_len * half_dim;
        let mut cos_data = Vec::with_capacity(total);
        let mut sin_data = Vec::with_capacity(total);

        for pos in 0..self.max_seq_len {
            for &t in &theta {
                let angle = pos as f32 * t;
                cos_data.push(angle.cos());
                sin_data.push(angle.sin());
            }
        }

        RotaryPositionalEmbeddings {
            cos_data,
            sin_data,
            dim: self.dim,
            max_seq_len: self.max_seq_len,
            base: self.base,
        }
    }
}

impl RotaryPositionalEmbeddings {
    /// Apply rotary embeddings to input tensor.
    ///
    /// # Arguments
    /// * `x` - Input tensor of shape `[batch, seq_len, n_heads, head_dim]`
    /// * `input_pos` - Optional position indices. If None, uses sequential positions.
    ///
    /// # Returns
    /// Tensor with rotary embeddings applied, same shape as input.
    pub fn forward<B: Backend>(
        &self,
        x: Tensor<B, 4>,
        input_pos: Option<Tensor<B, 1, Int>>,
    ) -> Tensor<B, 4> {
        let [batch, seq_len, n_heads, head_dim] = x.dims();
        let half_dim = head_dim / 2;
        let device = x.device();

        // Get cos/sin values for the positions
        let (cos, sin) = match input_pos {
            Some(pos) => {
                // Create full cache and select specific positions
                let cos_full =
                    Tensor::<B, 1>::from_floats(self.cos_data.as_slice(), &device)
                        .reshape([self.max_seq_len, half_dim]);
                let sin_full =
                    Tensor::<B, 1>::from_floats(self.sin_data.as_slice(), &device)
                        .reshape([self.max_seq_len, half_dim]);

                let cos = cos_full.select(0, pos.clone());
                let sin = sin_full.select(0, pos);
                (cos, sin)
            }
            None => {
                // Only create tensors for the needed positions [0..seq_len]
                let n_elements = seq_len * half_dim;
                let cos = Tensor::<B, 1>::from_floats(
                    &self.cos_data[..n_elements],
                    &device,
                )
                .reshape([seq_len, half_dim]);
                let sin = Tensor::<B, 1>::from_floats(
                    &self.sin_data[..n_elements],
                    &device,
                )
                .reshape([seq_len, half_dim]);
                (cos, sin)
            }
        };

        // Reshape x to [batch, seq_len, n_heads, head_dim // 2, 2]
        let x_reshaped = x.reshape([batch, seq_len, n_heads, half_dim, 2]);

        // Extract even and odd components
        let x0 = x_reshaped
            .clone()
            .slice([0..batch, 0..seq_len, 0..n_heads, 0..half_dim, 0..1]);
        let x1 = x_reshaped.slice([0..batch, 0..seq_len, 0..n_heads, 0..half_dim, 1..2]);

        // Reshape cos/sin for broadcasting: [seq_len, half_dim] -> [1, seq_len, 1, half_dim, 1]
        let cos: Tensor<B, 5> = cos
            .unsqueeze_dim::<3>(0)
            .unsqueeze_dim::<4>(2)
            .unsqueeze_dim::<5>(4);
        let sin: Tensor<B, 5> = sin
            .unsqueeze_dim::<3>(0)
            .unsqueeze_dim::<4>(2)
            .unsqueeze_dim::<5>(4);

        // Apply rotation:
        // x_out[..., 0] = x[..., 0] * cos - x[..., 1] * sin
        // x_out[..., 1] = x[..., 1] * cos + x[..., 0] * sin
        let x_out_0 = x0.clone() * cos.clone() - x1.clone() * sin.clone();
        let x_out_1 = x1 * cos + x0 * sin;

        // Stack and flatten back to [batch, seq_len, n_heads, head_dim]
        let x_out = Tensor::cat(vec![x_out_0, x_out_1], 4);
        x_out.reshape([batch, seq_len, n_heads, head_dim])
    }

    /// Rebuild the cache for a new sequence length.
    pub fn rebuild_cache(&mut self, new_max_seq_len: usize) {
        if new_max_seq_len <= self.max_seq_len {
            return;
        }

        let half_dim = self.dim / 2;

        let theta: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / (self.base as f32).powf((2 * i) as f32 / self.dim as f32))
            .collect();

        let total = new_max_seq_len * half_dim;
        let mut cos_data = Vec::with_capacity(total);
        let mut sin_data = Vec::with_capacity(total);

        for pos in 0..new_max_seq_len {
            for &t in &theta {
                let angle = pos as f32 * t;
                cos_data.push(angle.cos());
                sin_data.push(angle.sin());
            }
        }

        self.cos_data = cos_data;
        self.sin_data = sin_data;
        self.max_seq_len = new_max_seq_len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32>;

    #[test]
    fn test_rope_shape() {
        let device = Default::default();
        let config = RopeConfig::new(64);
        let rope = config.init();

        let x = Tensor::<TestBackend, 4>::zeros([2, 10, 8, 64], &device);
        let output = rope.forward(x, None);

        assert_eq!(output.dims(), [2, 10, 8, 64]);
    }
}
