//! Chat with Qwen3 in the terminal. The conversation is kept in the model's KV
//! cache: each turn tokenizes only the new turn and current answer, then reuses
//! the unchanged prefix.

mod config;
mod gpu;
mod weights;

use crate::config::{GenerationConfig, ModelConfig};
use crate::gpu::GpuModel;
use crate::weights::Weights;
use anyhow::{anyhow, bail, Context, Result};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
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
        if self.decode_secs > 0.0 {
            self.tokens as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

/// Conversation state. The engine tracks the single token prefix currently in
/// VRAM and only reuses it while this chat remains active.
pub struct Chat {
    id: u64,
    history_ids: Vec<u32>,
    cached: Vec<u32>,
    reusable_prefix: usize,
}

static NEXT_CHAT_ID: AtomicU64 = AtomicU64::new(1);

impl Default for Chat {
    fn default() -> Self {
        Self {
            id: NEXT_CHAT_ID.fetch_add(1, Ordering::Relaxed),
            history_ids: Vec::new(),
            cached: Vec::new(),
            reusable_prefix: 0,
        }
    }
}

impl Chat {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

pub struct Engine {
    gen_cfg: GenerationConfig,
    tokenizer: Tokenizer,
    assistant_ids: Vec<u32>,
    gpu: GpuModel,
    /// The GPU has one KV cache, so it can only reuse one chat at a time.
    active_chat_id: Option<u64>,
}

const ASSISTANT_TURN: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

impl Engine {
    /// Loads the model from `dir` onto the GPU.
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = ModelConfig::load(dir)?;
        let gen_cfg = GenerationConfig::load(dir)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("loading tokenizer: {e}"))?;
        let assistant_ids = tokenizer
            .encode(ASSISTANT_TURN, false)
            .map_err(|e| anyhow!("encoding assistant prompt: {e}"))?
            .get_ids()
            .to_vec();

        eprintln!("loading weights (GPU)...");
        let mut weights = Weights::load(&dir.join("model.safetensors"))?;
        let gpu = GpuModel::load(&cfg, &mut weights).context("loading GPU model")?;
        eprintln!("using GPU: {}", gpu.adapter_name);

        Ok(Self {
            gen_cfg,
            tokenizer,
            assistant_ids,
            gpu,
            active_chat_id: None,
        })
    }

    /// One user turn in `chat`. Encodes only the new user text and the current
    /// assistant response, reuses the cached prefix, then decodes greedily.
    pub fn chat_turn(&mut self, chat: &mut Chat, user: &str, max_new: usize) -> Result<Generation> {
        // The special ChatML markers separate turns, so tokenizing this user
        // segment is independent of all earlier conversation text.
        let user_text = format!("<|im_start|>user\n{user}<|im_end|>\n");
        let user_ids = self
            .tokenizer
            .encode(user_text.as_str(), false)
            .map_err(|e| anyhow!("encoding prompt: {e}"))?
            .get_ids()
            .to_vec();
        if user_ids.is_empty() || self.assistant_ids.is_empty() {
            bail!("prompt encoded to zero tokens");
        }

        let assistant_start = chat.history_ids.len() + user_ids.len();
        let prompt_len = assistant_start + self.assistant_ids.len();
        let reused = if self.active_chat_id == Some(chat.id) {
            chat.reusable_prefix
                .min(chat.cached.len())
                .min(prompt_len - 1)
        } else {
            0
        };
        // Stop before the context window is full, so a turn never fails midway.
        let budget = self.gpu.max_ctx().saturating_sub(prompt_len);
        if budget == 0 {
            bail!(
                "conversation is full ({} tokens); type /reset to start a new one",
                prompt_len
            );
        }
        let max_new = max_new.min(budget);

        let prompt_suffix: Vec<u32> = chat
            .history_ids
            .iter()
            .chain(&user_ids)
            .chain(&self.assistant_ids)
            .skip(reused)
            .copied()
            .collect();

        // Any failure after truncation may leave the device cache partially
        // updated, so only mark it reusable once the turn has fully completed.
        self.active_chat_id = None;
        self.gpu.truncate(reused);
        let prefill_start = Instant::now();
        let first_token = self.gpu.prefill(&prompt_suffix)?;
        let prefill_secs = prefill_start.elapsed().as_secs_f64();

        let decode_start = Instant::now();
        let mut generated: Vec<u32> = Vec::with_capacity(max_new);
        let mut next_token = Some(first_token);
        for step in 0..max_new {
            let next = next_token.context("next token requested")?;
            if self.gen_cfg.eos_token_ids.contains(&next) {
                break;
            }
            generated.push(next);
            // Each next token depends on this one, so submit and read one step.
            // The final body pass keeps its KV entry without an unused logit pass.
            let want_token = step + 1 < max_new;
            let output = self.gpu.forward(next, want_token)?;
            if want_token {
                next_token = Some(output.context("next token requested")?);
            }
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();

        // Re-render only this assistant response. Its text may tokenize
        // differently from the generated IDs, so replace the current
        // assistant segment in the canonical history and record the matching
        // prefix for the next turn.
        let raw = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decoding: {e}"))?;
        let assistant_text = format!("{ASSISTANT_TURN}{raw}<|im_end|>\n");
        let assistant_history_ids = self
            .tokenizer
            .encode(assistant_text.as_str(), false)
            .map_err(|e| anyhow!("encoding assistant response: {e}"))?
            .get_ids()
            .to_vec();

        chat.cached.truncate(reused);
        chat.cached.extend_from_slice(&prompt_suffix);
        chat.cached.extend_from_slice(&generated);
        chat.history_ids.extend_from_slice(&user_ids);
        chat.history_ids.extend_from_slice(&assistant_history_ids);
        let matching_tail = chat
            .cached
            .iter()
            .skip(assistant_start)
            .zip(chat.history_ids.iter().skip(assistant_start))
            .take_while(|(a, b)| a == b)
            .count();
        chat.reusable_prefix = assistant_start + matching_tail;
        self.active_chat_id = Some(chat.id);

        Ok(Generation {
            text: raw.trim().to_string(),
            tokens: generated.len(),
            prompt_tokens: prompt_len - reused,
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

const DEFAULT_MODEL_DIR: &str = "src/qwen3/qwen3_0.6B";

const USAGE: &str = "usage: qwen3 [model_dir]

  Chats with the model on the GPU. model_dir defaults to src/qwen3/qwen3_0.6B.";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let mut dir = None;
    for arg in &args {
        if arg.starts_with('-') {
            bail!("unknown option '{arg}'\n{USAGE}");
        }
        if dir.replace(arg.as_str()).is_some() {
            bail!("expected at most one model directory\n{USAGE}");
        }
    }
    let mut engine = Engine::load(Path::new(dir.unwrap_or(DEFAULT_MODEL_DIR)))?;
    interactive(&mut engine, 256)
}
