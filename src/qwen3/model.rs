//! Qwen3 decoder: weights, KV cache, and single-token forward pass.

use crate::config::ModelConfig;
use crate::ops::{apply_rope, dot, matvec, rms_norm, silu, softmax};
use crate::weights::Weights;
use anyhow::Result;

struct Layer {
    input_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

/// Keys and values for every processed position, one flat buffer per layer.
/// Layout per layer: [position][kv_head][head_dim].
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_dim: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        Self {
            k: vec![Vec::new(); cfg.num_hidden_layers],
            v: vec![Vec::new(); cfg.num_hidden_layers],
            kv_dim: cfg.num_key_value_heads * cfg.head_dim(),
        }
    }

    /// Number of positions cached so far.
    pub fn len(&self) -> usize {
        self.k[0].len() / self.kv_dim
    }

    /// Drops every position at or after `len`.
    pub fn truncate(&mut self, len: usize) {
        for buf in self.k.iter_mut().chain(self.v.iter_mut()) {
            buf.truncate(len * self.kv_dim);
        }
    }
}

pub struct Qwen3 {
    cfg: ModelConfig,
    embed: Vec<f32>,
    /// `None` when the output head is tied to the embedding matrix.
    lm_head: Option<Vec<f32>>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
}

impl Qwen3 {
    pub fn load(cfg: &ModelConfig, w: &mut Weights) -> Result<Self> {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let inter = cfg.intermediate_size;

        let embed = w.take("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
        let lm_head = if w.contains("lm_head.weight") {
            Some(w.take("lm_head.weight", &[cfg.vocab_size, h])?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                input_norm: w.take(&format!("{p}.input_layernorm.weight"), &[h])?,
                q_proj: w.take(&format!("{p}.self_attn.q_proj.weight"), &[nh * hd, h])?,
                k_proj: w.take(&format!("{p}.self_attn.k_proj.weight"), &[nkv * hd, h])?,
                v_proj: w.take(&format!("{p}.self_attn.v_proj.weight"), &[nkv * hd, h])?,
                o_proj: w.take(&format!("{p}.self_attn.o_proj.weight"), &[h, nh * hd])?,
                q_norm: w.take(&format!("{p}.self_attn.q_norm.weight"), &[hd])?,
                k_norm: w.take(&format!("{p}.self_attn.k_norm.weight"), &[hd])?,
                post_norm: w.take(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
                gate_proj: w.take(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?,
                up_proj: w.take(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
                down_proj: w.take(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?,
            });
        }

        let final_norm = w.take("model.norm.weight", &[h])?;
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            lm_head,
            layers,
            final_norm,
        })
    }

    /// Processes one token at the next free position and appends its K/V to
    /// the cache. Returns logits over the vocabulary only if `want_logits`.
    pub fn forward(&self, cache: &mut KvCache, token: u32, want_logits: bool) -> Option<Vec<f32>> {
        let c = &self.cfg;
        let h = c.hidden_size;
        let hd = c.head_dim();
        let nh = c.num_attention_heads;
        let nkv = c.num_key_value_heads;
        let kv_dim = nkv * hd;
        let inter = c.intermediate_size;
        let eps = c.rms_norm_eps;
        let pos = cache.len();

        let t = token as usize;
        let mut x = self.embed[t * h..(t + 1) * h].to_vec();

        for (li, layer) in self.layers.iter().enumerate() {
            // Attention block
            let mut xn = x.clone();
            rms_norm(&mut xn, &layer.input_norm, eps);

            let mut q = vec![0.0; nh * hd];
            let mut k = vec![0.0; kv_dim];
            let mut v = vec![0.0; kv_dim];
            matvec(&layer.q_proj, nh * hd, h, &xn, &mut q);
            matvec(&layer.k_proj, kv_dim, h, &xn, &mut k);
            matvec(&layer.v_proj, kv_dim, h, &xn, &mut v);

            // Qwen3-specific: RMSNorm per head on q and k, before RoPE.
            for head in q.chunks_exact_mut(hd) {
                rms_norm(head, &layer.q_norm, eps);
            }
            for head in k.chunks_exact_mut(hd) {
                rms_norm(head, &layer.k_norm, eps);
            }
            apply_rope(&mut q, nh, hd, pos, c.rope_theta);
            apply_rope(&mut k, nkv, hd, pos, c.rope_theta);

            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);

            // Grouped-query attention: each group of `nh / nkv` query heads
            // shares one KV head.
            let seq = pos + 1;
            let group = nh / nkv;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut attn = vec![0.0; nh * hd];
            let mut scores = vec![0.0; seq];
            for head in 0..nh {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                for s in 0..seq {
                    let off = s * kv_dim + kvh * hd;
                    scores[s] = dot(qh, &cache.k[li][off..off + hd]) * scale;
                }
                softmax(&mut scores);
                let out = &mut attn[head * hd..(head + 1) * hd];
                for s in 0..seq {
                    let off = s * kv_dim + kvh * hd;
                    let w = scores[s];
                    for (o, val) in out.iter_mut().zip(&cache.v[li][off..off + hd]) {
                        *o += w * val;
                    }
                }
            }

            let mut proj = vec![0.0; h];
            matvec(&layer.o_proj, h, nh * hd, &attn, &mut proj);
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }

            // MLP block (SwiGLU)
            let mut xn = x.clone();
            rms_norm(&mut xn, &layer.post_norm, eps);

            let mut gate = vec![0.0; inter];
            let mut up = vec![0.0; inter];
            matvec(&layer.gate_proj, inter, h, &xn, &mut gate);
            matvec(&layer.up_proj, inter, h, &xn, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = silu(*g) * u;
            }

            let mut down = vec![0.0; h];
            matvec(&layer.down_proj, h, inter, &gate, &mut down);
            for (xi, d) in x.iter_mut().zip(&down) {
                *xi += d;
            }
        }

        if !want_logits {
            return None;
        }

        rms_norm(&mut x, &self.final_norm, eps);
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let mut logits = vec![0.0; c.vocab_size];
        matvec(head, c.vocab_size, h, &x, &mut logits);
        Some(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Loads the real checkpoint and runs one token. Needs ~3 GB RAM.
    /// Run with: QWEN3_MODEL_DIR=<dir> cargo test -- --ignored
    #[test]
    #[ignore = "needs QWEN3_MODEL_DIR pointing at a qwen3_0.6B download"]
    fn loads_real_weights_and_runs_one_token() {
        let dir = PathBuf::from(std::env::var("QWEN3_MODEL_DIR").unwrap());
        let cfg = ModelConfig::load(&dir).unwrap();
        let mut w = Weights::load(&dir.join("model.safetensors")).unwrap();
        let model = Qwen3::load(&cfg, &mut w).unwrap();

        let mut cache = KvCache::new(&cfg);
        let logits = model.forward(&mut cache, 0, true).unwrap();
        assert_eq!(logits.len(), cfg.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(cache.len(), 1);
    }
}
