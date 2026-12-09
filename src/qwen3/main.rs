//! Chat with Qwen3 in the terminal. The conversation is kept in the model's KV
//! cache: each turn only runs the tokens that are new since the last turn, and
//! the cache is trimmed back to the longest prefix that still matches the text.

mod config;
mod gpu;
mod model;
mod ops;
mod weights;

use crate::config::{GenerationConfig, ModelConfig};
use crate::gpu::{GpuModel, MAX_CTX};
use crate::model::{KvCache, Qwen3};
use crate::weights::Weights;
use anyhow::{anyhow, bail, Context, Result};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

/// One completed answer and how long each phase took.
pub struct Generation {
    pub text: String,
    /// Generated tokens.
    pub tokens: usize,
    /// Prompt tokens that had to be processed this turn.
    pub prompt_tokens: usize,
    /// Prompt tokens reused from the KV cache (earlier turns).
    pub reused_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
}

impl Generation {
    /// Generated tokens per second, measured over decoding only.
    pub fn tok_per_sec(&self) -> f64 {
        self.tokens as f64 / self.decode_secs
    }
}

/// Conversation state. `history` is the ChatML text of finished turns;
/// `cached` is the token sequence the KV cache currently holds for it.
#[derive(Default)]
pub struct Chat {
    history: String,
    cached: Vec<u32>,
}

impl Chat {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

enum Backend {
    Cpu { model: Qwen3, cache: KvCache },
    Gpu(GpuModel),
}

impl Backend {
    /// Keeps the first `len` cached positions and discards the rest.
    fn truncate(&mut self, len: usize) {
        match self {
            Backend::Cpu { cache, .. } => cache.truncate(len),
            Backend::Gpu(g) => g.truncate(len),
        }
    }

    /// Maximum number of positions the backend can hold, if limited.
    fn max_ctx(&self) -> Option<usize> {
        match self {
            Backend::Cpu { .. } => None,
            Backend::Gpu(_) => Some(MAX_CTX),
        }
    }

    fn forward(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>> {
        match self {
            Backend::Cpu { model, cache, .. } => Ok(model.forward(cache, token, want_logits)),
            Backend::Gpu(g) => g.forward(token, want_logits),
        }
    }
}

pub struct Engine {
    gen_cfg: GenerationConfig,
    tokenizer: Tokenizer,
    backend: Backend,
}

impl Engine {
    /// Loads the model from `dir`. Uses the GPU unless `use_cpu` is set or no
    /// GPU is available.
    pub fn load(dir: &Path, use_cpu: bool) -> Result<Self> {
        let cfg = ModelConfig::load(dir)?;
        let gen_cfg = GenerationConfig::load(dir)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("loading tokenizer: {e}"))?;

        let backend = if use_cpu {
            eprintln!("loading weights (CPU)...");
            load_cpu(dir, &cfg)?
        } else {
            eprintln!("loading weights (GPU)...");
            let mut weights = Weights::load(&dir.join("model.safetensors"))?;
            match GpuModel::load(&cfg, &mut weights) {
                Ok(g) => {
                    eprintln!("using GPU: {}", g.adapter_name);
                    Backend::Gpu(g)
                }
                Err(e) => {
                    eprintln!("GPU unavailable ({e:#}); falling back to CPU");
                    drop(weights);
                    load_cpu(dir, &cfg)?
                }
            }
        };

        Ok(Self {
            gen_cfg,
            tokenizer,
            backend,
        })
    }

    /// One user turn in `chat`. Reuses the cached prefix, prefills the rest,
    /// then decodes greedily until end-of-turn or `max_new` tokens.
    pub fn chat_turn(&mut self, chat: &mut Chat, user: &str, max_new: usize) -> Result<Generation> {
        // ChatML turn in non-thinking mode: the empty think block is part of
        // every assistant turn, so the cache matches the text on later turns.
        let turn = format!(
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let full = format!("{}{}", chat.history, turn);
        let ids = self
            .tokenizer
            .encode(full.as_str(), false)
            .map_err(|e| anyhow!("encoding prompt: {e}"))?
            .get_ids()
            .to_vec();
        if ids.is_empty() {
            bail!("prompt encoded to zero tokens");
        }

        // Reuse the cached prefix, but always run at least the last token so
        // there are logits to sample from.
        let reused = chat
            .cached
            .iter()
            .zip(&ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len() - 1);

        // Stop before the context window is full, so a turn never fails midway.
        let budget = match self.backend.max_ctx() {
            Some(limit) => limit.saturating_sub(ids.len()),
            None => usize::MAX,
        };
        if budget == 0 {
            bail!(
                "conversation is full ({} tokens); type /reset to start a new one",
                ids.len()
            );
        }
        let max_new = max_new.min(budget);

        self.backend.truncate(reused);
        let prefill_start = Instant::now();
        let mut logits = Vec::new();
        for (i, &id) in ids.iter().enumerate().skip(reused) {
            let last = i + 1 == ids.len();
            if let Some(l) = self.backend.forward(id, last)? {
                logits = l;
            }
        }
        let prefill_secs = prefill_start.elapsed().as_secs_f64();

        let decode_start = Instant::now();
        let mut generated: Vec<u32> = Vec::new();
        for _ in 0..max_new {
            let next = argmax(&logits) as u32;
            if self.gen_cfg.eos_token_ids.contains(&next) {
                break;
            }
            generated.push(next);
            logits = self
                .backend
                .forward(next, true)?
                .context("logits requested")?;
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();

        // Every generated token was fed to the model, so the cache now holds
        // the prompt followed by the answer.
        let raw = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decoding: {e}"))?;
        let mut cached = ids.clone();
        cached.extend_from_slice(&generated);
        chat.cached = cached;
        chat.history = format!("{full}{raw}<|im_end|>\n");

        Ok(Generation {
            text: raw.trim().to_string(),
            tokens: generated.len(),
            prompt_tokens: ids.len() - reused,
            reused_tokens: reused,
            prefill_secs,
            decode_secs,
        })
    }
}

/// Chats in the terminal. The conversation continues across prompts.
/// `/reset` starts a new conversation; `/exit`, an empty line, or end of input quits.
fn interactive(engine: &mut Engine, max_new: usize) -> Result<()> {
    println!("Chat with the model. /reset starts a new conversation, /exit quits.");
    let stdin = io::stdin();
    let mut chat = Chat::default();
    loop {
        print!("\nyou> ");
        io::stdout().flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            break;
        }
        if prompt == "/reset" {
            chat.reset();
            println!("conversation cleared");
            continue;
        }
        if prompt == "/exit" {
            break;
        }

        match engine.chat_turn(&mut chat, prompt, max_new) {
            Ok(generation) => print_result(&generation),
            Err(e) => eprintln!("error: {e:#}"),
        }
    }
    Ok(())
}

fn print_result(g: &Generation) {
    println!("\n{}", g.text);
    println!(
        "\n[{:.1} tok/s: {} tokens in {:.2}s | prompt: {} new tokens in {:.2}s, {} reused]",
        g.tok_per_sec(),
        g.tokens,
        g.decode_secs,
        g.prompt_tokens,
        g.prefill_secs,
        g.reused_tokens
    );
}

fn load_cpu(dir: &Path, cfg: &ModelConfig) -> Result<Backend> {
    let mut weights = Weights::load(&dir.join("model.safetensors"))?;
    let model = Qwen3::load(cfg, &mut weights)?;
    Ok(Backend::Cpu {
        model,
        cache: KvCache::new(cfg),
    })
}

pub fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("empty logits")
}

const DEFAULT_MODEL_DIR: &str = "src/qwen3/qwen3_0.6B";

const USAGE: &str = "usage: qwen3 [--cpu] [model_dir]

  Chats with the model. model_dir defaults to models/qwen3_0.6B.
  --cpu forces the CPU backend (default: GPU via Vulkan/DX12, CPU if no GPU is found).";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let use_cpu = args.iter().any(|a| a == "--cpu");
    let dir = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map_or(DEFAULT_MODEL_DIR, String::as_str);
    let mut engine = Engine::load(Path::new(dir), use_cpu)?;
    interactive(&mut engine, 256)
}
