//! KV Cache implementations for transformer inference.
//!
//! Provides two cache strategies:
//! - `RollingStepKVCache`: Sliding window that drops oldest step when full
//! - `AccumulatingKVCache`: Simple accumulation for action decoder

use burn::tensor::{backend::Backend, Tensor};

/// State container for KV cache.
#[derive(Clone, Debug)]
pub struct KVCacheState<B: Backend> {
    /// Key cache: [batch, n_kv_heads, seq_len, head_dim]
    pub k_cache: Tensor<B, 4>,
    /// Value cache: [batch, n_kv_heads, seq_len, head_dim]
    pub v_cache: Tensor<B, 4>,
}

impl<B: Backend> KVCacheState<B> {
    /// Create an empty cache state.
    pub fn empty(
        batch_size: usize,
        num_kv_heads: usize,
        embed_size_per_head: usize,
        device: &B::Device,
    ) -> Self {
        // Start with sequence length 0
        let k_cache = Tensor::zeros([batch_size, num_kv_heads, 0, embed_size_per_head], device);
        let v_cache = Tensor::zeros([batch_size, num_kv_heads, 0, embed_size_per_head], device);
        Self { k_cache, v_cache }
    }

    /// Current sequence length in cache.
    pub fn seq_len(&self) -> usize {
        self.k_cache.dims()[2]
    }
}

/// Configuration for rolling KV cache.
#[derive(Clone, Debug)]
pub struct RollingStepKVCacheConfig {
    /// Number of tokens per step
    pub step_size: usize,
    /// Maximum number of steps to keep
    pub max_steps: usize,
    /// Number of KV heads
    pub num_kv_heads: usize,
    /// Embedding size per head
    pub embed_size_per_head: usize,
}

impl RollingStepKVCacheConfig {
    /// Maximum sequence length in cache.
    pub fn max_seq_len(&self) -> usize {
        self.step_size * self.max_steps
    }
}

/// Rolling step KV cache for streaming inference.
///
/// When the cache is full, the oldest `step_size` tokens are dropped
/// to make room for new tokens.
#[derive(Clone, Debug)]
pub struct RollingStepKVCache {
    /// Number of tokens per step
    pub step_size: usize,
    /// Maximum number of steps
    pub max_steps: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Number of KV heads
    pub num_kv_heads: usize,
    /// Embedding size per head
    pub embed_size_per_head: usize,
}

impl RollingStepKVCache {
    /// Create a new rolling KV cache.
    pub fn new(config: RollingStepKVCacheConfig) -> Self {
        Self {
            step_size: config.step_size,
            max_steps: config.max_steps,
            max_seq_len: config.max_seq_len(),
            num_kv_heads: config.num_kv_heads,
            embed_size_per_head: config.embed_size_per_head,
        }
    }

    /// Initialize an empty cache state.
    pub fn init_state<B: Backend>(
        &self,
        batch_size: usize,
        device: &B::Device,
    ) -> KVCacheState<B> {
        KVCacheState::empty(
            batch_size,
            self.num_kv_heads,
            self.embed_size_per_head,
            device,
        )
    }

    /// Update the cache with new key-value pairs.
    ///
    /// # Arguments
    /// * `state` - Current cache state
    /// * `k_val` - New keys: [batch, n_kv_heads, new_seq_len, head_dim]
    /// * `v_val` - New values: [batch, n_kv_heads, new_seq_len, head_dim]
    /// * `should_grow` - If Some(true), always grow; if Some(false), always roll;
    ///                   if None, decide based on current size
    ///
    /// # Returns
    /// * Updated key tensor (concatenated with cache)
    /// * Updated value tensor (concatenated with cache)
    /// * New cache state
    pub fn update<B: Backend>(
        &self,
        state: &KVCacheState<B>,
        k_val: Tensor<B, 4>,
        v_val: Tensor<B, 4>,
        should_grow: Option<bool>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>, KVCacheState<B>) {
        let [batch, n_heads, current_len, head_dim] = state.k_cache.dims();
        let new_len = k_val.dims()[2];

        // Determine whether to grow or roll
        let grow = should_grow.unwrap_or(current_len + new_len <= self.max_seq_len);

        let (k_cache, v_cache) = if grow {
            // Just append
            (state.k_cache.clone(), state.v_cache.clone())
        } else {
            // Drop oldest step_size tokens
            let start = self.step_size;
            (
                state.k_cache.clone().slice([0..batch, 0..n_heads, start..current_len, 0..head_dim]),
                state.v_cache.clone().slice([0..batch, 0..n_heads, start..current_len, 0..head_dim]),
            )
        };

        // Concatenate new values
        let new_k_cache = Tensor::cat(vec![k_cache, k_val], 2);
        let new_v_cache = Tensor::cat(vec![v_cache, v_val], 2);

        let new_state = KVCacheState {
            k_cache: new_k_cache.clone(),
            v_cache: new_v_cache.clone(),
        };

        (new_k_cache, new_v_cache, new_state)
    }
}

/// Accumulating KV cache for action decoder.
///
/// Simply accumulates key-value pairs without rolling.
/// Reset manually when needed.
#[derive(Clone, Debug)]
pub struct AccumulatingKVCache {
    /// Number of KV heads
    pub num_kv_heads: usize,
    /// Embedding size per head
    pub embed_size_per_head: usize,
}

impl AccumulatingKVCache {
    /// Create a new accumulating cache.
    pub fn new(num_kv_heads: usize, embed_size_per_head: usize) -> Self {
        Self {
            num_kv_heads,
            embed_size_per_head,
        }
    }

    /// Initialize an empty cache state.
    pub fn init_state<B: Backend>(
        &self,
        batch_size: usize,
        device: &B::Device,
    ) -> KVCacheState<B> {
        KVCacheState::empty(
            batch_size,
            self.num_kv_heads,
            self.embed_size_per_head,
            device,
        )
    }

    /// Update the cache by appending new key-value pairs.
    pub fn update<B: Backend>(
        &self,
        state: &KVCacheState<B>,
        k_val: Tensor<B, 4>,
        v_val: Tensor<B, 4>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>, KVCacheState<B>) {
        let new_k_cache = Tensor::cat(vec![state.k_cache.clone(), k_val], 2);
        let new_v_cache = Tensor::cat(vec![state.v_cache.clone(), v_val], 2);

        let new_state = KVCacheState {
            k_cache: new_k_cache.clone(),
            v_cache: new_v_cache.clone(),
        };

        (new_k_cache, new_v_cache, new_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32>;

    #[test]
    fn test_rolling_cache_grow() {
        let device = Default::default();
        let config = RollingStepKVCacheConfig {
            step_size: 10,
            max_steps: 5,
            num_kv_heads: 8,
            embed_size_per_head: 64,
        };
        let cache = RollingStepKVCache::new(config);
        let state = cache.init_state::<TestBackend>(2, &device);

        // Add 10 tokens
        let k_val = Tensor::<TestBackend, 4>::zeros([2, 8, 10, 64], &device);
        let v_val = Tensor::<TestBackend, 4>::zeros([2, 8, 10, 64], &device);
        let (k, _v, new_state) = cache.update(&state, k_val, v_val, None);

        assert_eq!(k.dims()[2], 10);
        assert_eq!(new_state.seq_len(), 10);
    }

    #[test]
    fn test_rolling_cache_roll() {
        let device = Default::default();
        let config = RollingStepKVCacheConfig {
            step_size: 10,
            max_steps: 2,
            num_kv_heads: 8,
            embed_size_per_head: 64,
        };
        let cache = RollingStepKVCache::new(config);

        // Start with full cache (20 tokens)
        let mut state = cache.init_state::<TestBackend>(2, &device);
        let k_val = Tensor::<TestBackend, 4>::zeros([2, 8, 20, 64], &device);
        let v_val = Tensor::<TestBackend, 4>::zeros([2, 8, 20, 64], &device);
        let (_, _, new_state) = cache.update(&state, k_val, v_val, Some(true));
        state = new_state;

        assert_eq!(state.seq_len(), 20);

        // Add 10 more - should roll
        let k_val = Tensor::<TestBackend, 4>::zeros([2, 8, 10, 64], &device);
        let v_val = Tensor::<TestBackend, 4>::zeros([2, 8, 10, 64], &device);
        let (k, _v, new_state) = cache.update(&state, k_val, v_val, None);

        // Should have 20 tokens (dropped 10, added 10)
        assert_eq!(k.dims()[2], 20);
        assert_eq!(new_state.seq_len(), 20);
    }
}
