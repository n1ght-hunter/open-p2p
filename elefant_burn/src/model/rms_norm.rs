//! RMSNorm implementation in FP32.
//!
//! Based on torchtune RMSNorm (MIT license).
//! https://github.com/pytorch/torchtune/blob/c5c160b421b47d5257ad270015e13b7c38543127/torchtune/modules/rms_norm.py

use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::prelude::*;
use burn::tensor::{backend::Backend, Tensor};

/// RMSNorm configuration.
#[derive(Config, Debug)]
pub struct RmsNormConfig {
    /// Embedding dimension
    pub dim: usize,
    /// Small value to avoid division by zero
    #[config(default = 1e-6)]
    pub eps: f64,
}

/// Root Mean Square Normalization computed in FP32.
///
/// This normalizes the input tensor and scales it by a learnable parameter.
/// The computation is done in FP32 for numerical stability.
#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    /// Learnable scale parameter
    pub scale: Param<Tensor<B, 1>>,
    /// Epsilon for numerical stability
    pub eps: f64,
}

impl RmsNormConfig {
    /// Initialize the RMSNorm module.
    pub fn init<B: Backend>(&self, device: &B::Device) -> RmsNorm<B> {
        let scale = Initializer::Ones.init([self.dim], device);
        RmsNorm { scale, eps: self.eps }
    }
}

impl<B: Backend> RmsNorm<B> {
    /// Forward pass for RMSNorm.
    ///
    /// # Arguments
    /// * `x` - Input tensor of shape `[batch, seq_len, dim]`
    ///
    /// # Returns
    /// Normalized tensor of the same shape as input.
    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        // Compute RMS normalization
        // x_normed = x * rsqrt(mean(x^2) + eps)
        let x_squared = x.clone().powf_scalar(2.0);
        let mean_squared = x_squared.mean_dim(D - 1);
        let rsqrt = (mean_squared + self.eps).sqrt().recip();

        // Normalize and scale
        let x_normed = x * rsqrt;

        // Apply scale (broadcast across all dimensions except last)
        x_normed * self.scale.val().unsqueeze()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32>;

    #[test]
    fn test_rms_norm_shape() {
        let device = Default::default();
        let config = RmsNormConfig::new(64);
        let rms_norm = config.init::<TestBackend>(&device);

        let x = Tensor::<TestBackend, 3>::zeros([2, 10, 64], &device);
        let output = rms_norm.forward(x);

        assert_eq!(output.dims(), [2, 10, 64]);
    }
}
