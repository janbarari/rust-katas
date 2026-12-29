//! Loads tensors from a `.safetensors` file. Matrix weights stay in bf16 for
//! GPU upload; normalization weights are widened to f32.

use anyhow::{bail, Context, Result};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

struct Tensor {
    shape: Vec<usize>,
    dtype: Dtype,
    // Byte offsets into `Weights::data`, so parsed tensors don't copy payloads.
    bytes: Range<usize>,
}

pub struct Weights {
    data: Vec<u8>,
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let st = SafeTensors::deserialize(&file)?;
        let file_start = file.as_ptr() as usize;
        let mut tensors = HashMap::new();
        for (name, view) in st.tensors() {
            let start = view.data().as_ptr() as usize - file_start;
            tensors.insert(
                name,
                Tensor {
                    shape: view.shape().to_vec(),
                    dtype: view.dtype(),
                    bytes: start..start + view.data().len(),
                },
            );
        }
        drop(st);
        Ok(Self {
            data: file,
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Removes a tensor (no copy) and checks its shape.
    fn remove(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self
            .tensors
            .remove(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if t.shape != shape {
            bail!("tensor {name}: expected shape {shape:?}, found {:?}", t.shape);
        }
        Ok(t)
    }

    /// Removes a tensor and returns it as f32.
    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.remove(name, shape)?;
        match t.dtype {
            Dtype::BF16 => Ok(bf16_to_f32(&self.data[t.bytes])),
            Dtype::F32 => Ok(self.data[t.bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            other => bail!("tensor {name} has unsupported dtype {other:?}"),
        }
    }

    /// Removes a BF16 tensor and borrows its raw little-endian bytes for GPU upload.
    pub fn take_bf16_bytes(&mut self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let t = self.remove(name, shape)?;
        if !matches!(t.dtype, Dtype::BF16) {
            bail!("tensor {name} is {:?}, expected BF16", t.dtype);
        }
        Ok(&self.data[t.bytes])
    }
}

/// bf16 is the top 16 bits of an f32, so widening is a shift.
pub fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_widening_is_exact() {
        // 1.0 = 0x3F80, -2.0 = 0xC000 in bf16
        let bytes = [0x80, 0x3F, 0x00, 0xC0];
        assert_eq!(bf16_to_f32(&bytes), vec![1.0, -2.0]);
    }
}
