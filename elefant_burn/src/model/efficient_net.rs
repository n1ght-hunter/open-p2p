//! EfficientNetB0 feature extractor (first 6 layers).
//!
//! This implements the feature extraction portion of EfficientNetB0
//! used for image tokenization.

use burn::module::Module;
use burn::nn::{
    conv::{Conv2d, Conv2dConfig},
    BatchNorm, BatchNormConfig, PaddingConfig2d,
};
use burn::prelude::*;
use burn::tensor::{activation::silu, backend::Backend, Tensor};

/// MBConv block configuration.
#[derive(Config, Debug)]
pub struct MBConvConfig {
    /// Input channels
    pub in_channels: usize,
    /// Output channels
    pub out_channels: usize,
    /// Expansion factor
    pub expand_ratio: usize,
    /// Kernel size for depthwise conv
    pub kernel_size: usize,
    /// Stride
    pub stride: usize,
    /// Whether to use squeeze-excitation
    #[config(default = true)]
    pub use_se: bool,
}

/// Mobile Inverted Bottleneck Convolution block.
#[derive(Module, Debug)]
pub struct MBConv<B: Backend> {
    /// Expansion convolution (optional)
    pub expand_conv: Option<Conv2d<B>>,
    pub expand_bn: Option<BatchNorm<B>>,
    /// Depthwise convolution
    pub depthwise_conv: Conv2d<B>,
    pub depthwise_bn: BatchNorm<B>,
    /// Squeeze-excitation (optional)
    pub se_reduce: Option<Conv2d<B>>,
    pub se_expand: Option<Conv2d<B>>,
    /// Projection convolution
    pub project_conv: Conv2d<B>,
    pub project_bn: BatchNorm<B>,
    /// Whether to use residual connection
    pub use_residual: bool,
}

impl MBConvConfig {
    /// Initialize MBConv block.
    pub fn init<B: Backend>(&self, device: &B::Device) -> MBConv<B> {
        let hidden_dim = self.in_channels * self.expand_ratio;
        let use_residual = self.stride == 1 && self.in_channels == self.out_channels;

        // Expansion layer (only if expand_ratio > 1)
        let (expand_conv, expand_bn) = if self.expand_ratio != 1 {
            let conv = Conv2dConfig::new([self.in_channels, hidden_dim], [1, 1])
                .with_bias(false)
                .init(device);
            let bn = BatchNormConfig::new(hidden_dim).init(device);
            (Some(conv), Some(bn))
        } else {
            (None, None)
        };

        // Depthwise convolution
        let padding = (self.kernel_size - 1) / 2;
        let depthwise_conv = Conv2dConfig::new([hidden_dim, hidden_dim], [self.kernel_size, self.kernel_size])
            .with_stride([self.stride, self.stride])
            .with_padding(PaddingConfig2d::Explicit(padding, padding))
            .with_groups(hidden_dim)
            .with_bias(false)
            .init(device);
        let depthwise_bn = BatchNormConfig::new(hidden_dim).init(device);

        // Squeeze-excitation
        let (se_reduce, se_expand) = if self.use_se {
            let se_channels = self.in_channels / 4;
            let reduce = Conv2dConfig::new([hidden_dim, se_channels], [1, 1]).init(device);
            let expand = Conv2dConfig::new([se_channels, hidden_dim], [1, 1]).init(device);
            (Some(reduce), Some(expand))
        } else {
            (None, None)
        };

        // Projection
        let project_conv = Conv2dConfig::new([hidden_dim, self.out_channels], [1, 1])
            .with_bias(false)
            .init(device);
        let project_bn = BatchNormConfig::new(self.out_channels).init(device);

        MBConv {
            expand_conv,
            expand_bn,
            depthwise_conv,
            depthwise_bn,
            se_reduce,
            se_expand,
            project_conv,
            project_bn,
            use_residual,
        }
    }
}

impl<B: Backend> MBConv<B> {
    /// Forward pass for MBConv block.
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let residual = x.clone();

        // Expansion
        let mut out = if let (Some(conv), Some(bn)) = (&self.expand_conv, &self.expand_bn) {
            silu(bn.forward(conv.forward(x)))
        } else {
            x
        };

        // Depthwise
        out = self.depthwise_conv.forward(out);
        out = silu(self.depthwise_bn.forward(out));

        // Squeeze-excitation
        if let (Some(reduce), Some(expand)) = (&self.se_reduce, &self.se_expand) {
            let [b, c, _h, _w] = out.dims();
            let se = out.clone().mean_dim(2).mean_dim(3);
            let se = se.reshape([b, c, 1, 1]);
            let se = silu(reduce.forward(se));
            let se = burn::tensor::activation::sigmoid(expand.forward(se));
            out = out * se;
        }

        // Projection
        out = self.project_conv.forward(out);
        out = self.project_bn.forward(out);

        // Residual
        if self.use_residual {
            out + residual
        } else {
            out
        }
    }
}

/// EfficientNetB0 features[0:6] configuration.
#[derive(Config, Debug)]
pub struct EfficientNetB0FeaturesConfig {}

/// EfficientNetB0 first 6 feature layers.
///
/// Output for 192x192 input: [B, 112, 12, 12]
#[derive(Module, Debug)]
pub struct EfficientNetB0Features<B: Backend> {
    /// Stem: Conv2d(3, 32) + BN + SiLU
    pub stem_conv: Conv2d<B>,
    pub stem_bn: BatchNorm<B>,
    /// Stage 1: MBConv1 (32 -> 16)
    pub stage1: MBConv<B>,
    /// Stage 2: MBConv6 (16 -> 24) x2
    pub stage2_0: MBConv<B>,
    pub stage2_1: MBConv<B>,
    /// Stage 3: MBConv6 (24 -> 40) x2
    pub stage3_0: MBConv<B>,
    pub stage3_1: MBConv<B>,
    /// Stage 4: MBConv6 (40 -> 80) x3
    pub stage4_0: MBConv<B>,
    pub stage4_1: MBConv<B>,
    pub stage4_2: MBConv<B>,
    /// Stage 5: MBConv6 (80 -> 112) x3
    pub stage5_0: MBConv<B>,
    pub stage5_1: MBConv<B>,
    pub stage5_2: MBConv<B>,
}

impl EfficientNetB0FeaturesConfig {
    /// Initialize EfficientNetB0 features.
    pub fn init<B: Backend>(&self, device: &B::Device) -> EfficientNetB0Features<B> {
        // Stem
        let stem_conv = Conv2dConfig::new([3, 32], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1))
            .with_bias(false)
            .init(device);
        let stem_bn = BatchNormConfig::new(32).init(device);

        // Stage 1: MBConv1, k3, s1, 32->16
        let stage1 = MBConvConfig::new(32, 16, 1, 3, 1).init(device);

        // Stage 2: MBConv6, k3, s2, 16->24 (first), then s1 (repeat)
        let stage2_0 = MBConvConfig::new(16, 24, 6, 3, 2).init(device);
        let stage2_1 = MBConvConfig::new(24, 24, 6, 3, 1).init(device);

        // Stage 3: MBConv6, k5, s2, 24->40 (first), then s1 (repeat)
        let stage3_0 = MBConvConfig::new(24, 40, 6, 5, 2).init(device);
        let stage3_1 = MBConvConfig::new(40, 40, 6, 5, 1).init(device);

        // Stage 4: MBConv6, k3, s2, 40->80 (first), then s1 (repeat)
        let stage4_0 = MBConvConfig::new(40, 80, 6, 3, 2).init(device);
        let stage4_1 = MBConvConfig::new(80, 80, 6, 3, 1).init(device);
        let stage4_2 = MBConvConfig::new(80, 80, 6, 3, 1).init(device);

        // Stage 5: MBConv6, k5, s1, 80->112
        let stage5_0 = MBConvConfig::new(80, 112, 6, 5, 1).init(device);
        let stage5_1 = MBConvConfig::new(112, 112, 6, 5, 1).init(device);
        let stage5_2 = MBConvConfig::new(112, 112, 6, 5, 1).init(device);

        EfficientNetB0Features {
            stem_conv,
            stem_bn,
            stage1,
            stage2_0,
            stage2_1,
            stage3_0,
            stage3_1,
            stage4_0,
            stage4_1,
            stage4_2,
            stage5_0,
            stage5_1,
            stage5_2,
        }
    }
}

impl<B: Backend> EfficientNetB0Features<B> {
    /// Forward pass.
    ///
    /// # Arguments
    /// * `x` - Input tensor: [batch, 3, height, width]
    ///
    /// # Returns
    /// Feature tensor: [batch, 112, height/16, width/16]
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        // Stem
        let x = self.stem_conv.forward(x);
        let x = silu(self.stem_bn.forward(x));

        // Stage 1
        let x = self.stage1.forward(x);

        // Stage 2
        let x = self.stage2_0.forward(x);
        let x = self.stage2_1.forward(x);

        // Stage 3
        let x = self.stage3_0.forward(x);
        let x = self.stage3_1.forward(x);

        // Stage 4
        let x = self.stage4_0.forward(x);
        let x = self.stage4_1.forward(x);
        let x = self.stage4_2.forward(x);

        // Stage 5
        let x = self.stage5_0.forward(x);
        let x = self.stage5_1.forward(x);
        self.stage5_2.forward(x)
    }
}
