//! Elefant Burn - Policy Transformer Inference in Burn RS
//!
//! This crate provides a Rust implementation of the Elefant policy transformer
//! for real-time inference using the Burn deep learning framework.

pub mod config;
pub mod inference;
pub mod kv_cache;
pub mod model;
pub mod text_tokenizer;
pub mod weight_loader;

pub use config::PolicyTransformerConfig;
pub use inference::InferenceState;
pub use kv_cache::{AccumulatingKVCache, KVCacheState, RollingStepKVCache};
pub use weight_loader::{
    build_ckpt_load_args, load_policy_transformer, load_policy_transformer_from_ckpt,
    restore_config_fields,
};
