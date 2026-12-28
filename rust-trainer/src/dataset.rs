//! Byte-level text dataset loader for zero-overhead language model training.

use std::fs;
use std::io;
use std::path::Path;

pub struct ByteDataset {
    tokens: Vec<usize>,
    cursor: usize,
}

impl ByteDataset {
    pub fn from_file(path: impl AsRef<Path>, vocab_size: usize) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let tokens = bytes.into_iter().map(|b| (b as usize) % vocab_size).collect();
        Ok(Self { tokens, cursor: 0 })
    }

    pub fn from_synthetic(len: usize, vocab_size: usize) -> Self {
        let tokens = (0..len).map(|i| (i * 7 + 3) % vocab_size).collect();
        Self { tokens, cursor: 0 }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Returns the next (inputs, targets) pair of length `seq_len`, wrapping around if needed.
    pub fn next_batch(&mut self, seq_len: usize, inputs: &mut Vec<usize>, targets: &mut Vec<usize>) {
        inputs.clear();
        targets.clear();
        let n = self.tokens.len();
        assert!(n >= 2, "dataset must have at least 2 tokens");
        for i in 0..seq_len {
            let idx = (self.cursor + i) % (n - 1);
            inputs.push(self.tokens[idx]);
            targets.push(self.tokens[idx + 1]);
        }
        self.cursor = (self.cursor + seq_len) % (n - 1);
    }
}
