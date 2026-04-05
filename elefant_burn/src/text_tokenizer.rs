//! Text tokenization using HuggingFace tokenizers.

use anyhow::Result;
use tokenizers::Tokenizer;

/// Text tokenizer wrapper for HuggingFace tokenizers.
pub struct TextTokenizer {
    tokenizer: Tokenizer,
    max_length: usize,
}

impl TextTokenizer {
    /// Load a tokenizer from a local file (tokenizer.json).
    pub fn from_file(path: &str) -> Result<Self> {
        let tokenizer =
            Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;
        Ok(Self {
            tokenizer,
            max_length: 512,
        })
    }

    /// Load a tokenizer from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let tokenizer = Tokenizer::from_bytes(bytes)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;
        Ok(Self {
            tokenizer,
            max_length: 512,
        })
    }

    /// Set the maximum sequence length.
    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    /// Tokenize text and return input IDs and attention mask.
    pub fn tokenize(&self, text: &str) -> Result<(Vec<u32>, Vec<u32>)> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("Encoding error: {}", e))?;

        let mut input_ids = encoding.get_ids().to_vec();
        let mut attention_mask = encoding.get_attention_mask().to_vec();

        // Truncate if needed
        input_ids.truncate(self.max_length);
        attention_mask.truncate(self.max_length);

        // Pad to max_length
        while input_ids.len() < self.max_length {
            input_ids.push(0);
            attention_mask.push(0);
        }

        Ok((input_ids, attention_mask))
    }

    /// Get vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
}
