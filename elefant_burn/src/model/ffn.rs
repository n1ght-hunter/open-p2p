//! SwiGLU Feed-Forward Network implementation.
//!
//! Based on PyTorch transformer building blocks.
//! https://pytorch.org/tutorials/intermediate/transformer_building_blocks.html

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{activation::silu, backend::Backend, Tensor};

/// SwiGLU FFN configuration.
#[derive(Config, Debug)]
pub struct SwiGluFfnConfig {
    /// Input/output dimension
    pub dim: usize,
    /// Multiple to round hidden_dim to (default 8)
    #[config(default = 8)]
    pub multiple_of: usize,
}

impl SwiGluFfnConfig {
    /// Calculate the hidden dimension using the SwiGLU formula.
    /// hidden_dim = multiple_of * ((2 * 4 * dim / 3 + multiple_of - 1) / multiple_of)
    pub fn hidden_dim(&self) -> usize {
        let hidden_raw = 2 * 4 * self.dim / 3;
        self.multiple_of * ((hidden_raw + self.multiple_of - 1) / self.multiple_of)
    }
}

/// Packed SwiGLU Feed-Forward Network.
///
/// This is an efficient implementation that packs the gate and up projections
/// into a single linear layer.
#[derive(Module, Debug)]
pub struct SwiGluFfn<B: Backend> {
    /// Combined gate + up projection: Linear(dim, 2 * hidden_dim)
    pub w13: Linear<B>,
    /// Down projection: Linear(hidden_dim, dim)
    pub w2: Linear<B>,
    /// Hidden dimension
    pub hidden_dim: usize,
}

impl SwiGluFfnConfig {
    /// Initialize the SwiGLU FFN module.
    pub fn init<B: Backend>(&self, device: &B::Device) -> SwiGluFfn<B> {
        let hidden_dim = self.hidden_dim();

        // w13 projects to 2 * hidden_dim (gate + up projection packed)
        let w13 = LinearConfig::new(self.dim, 2 * hidden_dim)
            .with_bias(false)
            .init(device);

        // w2 projects back to dim
        let w2 = LinearConfig::new(hidden_dim, self.dim)
            .with_bias(false)
            .init(device);

        SwiGluFfn {
            w13,
            w2,
            hidden_dim,
        }
    }
}

impl<B: Backend> SwiGluFfn<B> {
    /// Forward pass for SwiGLU FFN.
    ///
    /// # Arguments
    /// * `x` - Input tensor of shape `[batch, seq_len, dim]`
    ///
    /// # Returns
    /// Output tensor of shape `[batch, seq_len, dim]`
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _dim] = x.dims();

        // Project to 2 * hidden_dim
        let x13 = self.w13.forward(x);

        // Split into gate (x1) and up (x3) projections
        let x1 = x13.clone().slice([0..batch, 0..seq_len, 0..self.hidden_dim]);
        let x3 = x13.slice([0..batch, 0..seq_len, self.hidden_dim..2 * self.hidden_dim]);

        // SwiGLU: silu(x1) * x3
        let gate = silu(x1) * x3;

        // Project back to dim
        self.w2.forward(gate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32>;

    #[test]
    fn test_swiglu_hidden_dim() {
        // For dim=2048: hidden_dim = 8 * ((2 * 4 * 2048 / 3 + 7) / 8) = 5464
        let config = SwiGluFfnConfig::new(2048);
        assert_eq!(config.hidden_dim(), 5464);
    }

    #[test]
    fn test_swiglu_shape() {
        let device = Default::default();
        let config = SwiGluFfnConfig::new(64);
        let ffn = config.init::<TestBackend>(&device);

        let x = Tensor::<TestBackend, 3>::zeros([2, 10, 64], &device);
        let output = ffn.forward(x);

        assert_eq!(output.dims(), [2, 10, 64]);
    }
}
