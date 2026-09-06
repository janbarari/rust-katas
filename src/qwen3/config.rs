//! Parsing for the model's `config.json` and `generation_config.json`.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// Multiplier used to stretch positions for linear RoPE scaling.
    pub rope_scaling_factor: f64,
}

#[derive(Deserialize)]
struct RawModelConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default = "default_max_position_embeddings")]
    max_position_embeddings: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    #[serde(default)]
    rope_scaling: Option<RawRopeScaling>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRopeScaling {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    factor: Option<f64>,
}

fn default_max_position_embeddings() -> usize {
    4096
}

impl ModelConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading model config {}", path.display()))?;
        let raw: RawModelConfig = serde_json::from_str(&text)
            .with_context(|| format!("parsing model config {}", path.display()))?;
        Self::from_raw(raw).with_context(|| format!("validating model config {}", path.display()))
    }

    fn from_raw(raw: RawModelConfig) -> Result<Self> {
        for (name, value) in [
            ("hidden_size", raw.hidden_size),
            ("intermediate_size", raw.intermediate_size),
            ("num_hidden_layers", raw.num_hidden_layers),
            ("num_attention_heads", raw.num_attention_heads),
            ("num_key_value_heads", raw.num_key_value_heads),
            ("max_position_embeddings", raw.max_position_embeddings),
            ("vocab_size", raw.vocab_size),
        ] {
            if value == 0 {
                bail!("{name} must be greater than zero");
            }
            if value > u32::MAX as usize {
                bail!("{name} ({value}) exceeds the GPU shader's u32 limit");
            }
        }

        if raw.num_attention_heads % raw.num_key_value_heads != 0 {
            bail!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({}) for attention head mapping",
                raw.num_attention_heads,
                raw.num_key_value_heads
            );
        }

        let head_dim = match raw.head_dim {
            Some(head_dim) => head_dim,
            None => {
                if raw.hidden_size % raw.num_attention_heads != 0 {
                    bail!(
                        "hidden_size ({}) must be divisible by num_attention_heads ({}) when head_dim is not specified",
                        raw.hidden_size,
                        raw.num_attention_heads
                    );
                }
                raw.hidden_size / raw.num_attention_heads
            }
        };
        if head_dim < 2 || head_dim % 2 != 0 {
            bail!("head_dim ({head_dim}) must be a positive even number for RoPE");
        }
        if head_dim > u32::MAX as usize {
            bail!("head_dim ({head_dim}) exceeds the GPU shader's u32 limit");
        }
        let query_dim = raw
            .num_attention_heads
            .checked_mul(head_dim)
            .context("query attention dimension overflows usize")?;
        let kv_dim = raw
            .num_key_value_heads
            .checked_mul(head_dim)
            .context("key/value attention dimension overflows usize")?;
        if query_dim > u32::MAX as usize || kv_dim > u32::MAX as usize {
            bail!("attention dimensions exceed the GPU shader's u32 limit");
        }

        // The matrix-vector shader consumes inputs in pairs of bf16 values.
        if raw.hidden_size % 2 != 0 {
            bail!(
                "hidden_size ({}) must be even for the GPU matrix kernels",
                raw.hidden_size
            );
        }
        if raw.intermediate_size % 2 != 0 {
            bail!(
                "intermediate_size ({}) must be even for the GPU matrix kernels",
                raw.intermediate_size
            );
        }
        if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
            bail!("rms_norm_eps must be finite and greater than zero");
        }
        if !raw.rope_theta.is_finite() || raw.rope_theta <= 0.0 {
            bail!("rope_theta must be finite and greater than zero");
        }

        let rope_scaling_factor = match raw.rope_scaling {
            None => 1.0,
            Some(scaling) => {
                let rope_type = scaling
                    .rope_type
                    .as_deref()
                    .context("rope_scaling must specify rope_type (or legacy type)")?;
                match rope_type {
                    "default" => match scaling.factor {
                        None => 1.0,
                        Some(factor) if factor == 1.0 => 1.0,
                        Some(_) => bail!("rope_scaling type 'default' only supports factor 1"),
                    },
                    "linear" => {
                        let factor = scaling
                            .factor
                            .context("linear rope_scaling must specify factor")?;
                        if !factor.is_finite() || factor < 1.0 {
                            bail!("linear rope_scaling factor must be finite and at least 1");
                        }
                        factor
                    }
                    other => bail!(
                        "unsupported rope_scaling type '{other}'; supported types are 'default' and 'linear'"
                    ),
                }
            }
        };

        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            max_position_embeddings: raw.max_position_embeddings,
            head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            rope_scaling_factor,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct RawGenerationConfig {
    eos_token_id: OneOrMany,
}

pub struct GenerationConfig {
    pub eos_token_ids: Vec<u32>,
}

impl GenerationConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("generation_config.json"))?;
        let raw: RawGenerationConfig = serde_json::from_str(&text)?;
        let eos_token_ids = match raw.eos_token_id {
            OneOrMany::One(id) => vec![id],
            OneOrMany::Many(ids) => ids,
        };
        Ok(Self { eos_token_ids })
    }
}
