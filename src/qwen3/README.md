# Qwen3-0.6B in plain Rust

A from-scratch chat program for the Qwen3-0.6B language model. It loads the
weights, turns your text into tokens, runs the transformer one token at a time,
and prints the answer in the terminal.

No machine-learning framework is used (no PyTorch, candle, or similar). The
matrix math, attention, normalisation and rotary position embeddings are written
out by hand: once for the CPU (`model.rs` + `ops.rs`) and once as GPU compute
shaders (`gpu.rs` + `shaders.wgsl`). The tokenizer comes from the Hugging Face
`tokenizers` crate. The goal is that every step of inference is visible in code.

## Contents

- [Quick start](#quick-start)
- [The model in numbers](#the-model-in-numbers)
- [How it works](#how-it-works)
- [Step by step](#step-by-step)
- [What each file does](#what-each-file-does)
- [Conversation memory (KV cache reuse)](#conversation-memory-kv-cache-reuse)
- [Limits and caveats](#limits-and-caveats)
- [Tests](#tests)

## Quick start

1. Put the Qwen3-0.6B files in `src/qwen3/qwen3_0.6B/` (for example from the
   `Qwen/Qwen3-0.6B` repository on Hugging Face):
   `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`
   and `model.safetensors` (about 1.5 GB). These files are git-ignored.
   The code does not read `tokenizer_config.json`.

2. Run from the repository root:

   ```bash
   cargo run --release --bin qwen3 -- [--cpu] [model_dir]
   ```

   - `model_dir` defaults to `src/qwen3/qwen3_0.6B`.
   - `--cpu` forces the CPU backend. Without it the GPU is used when one is found.
   - `--help` prints the usage text.

3. Type a message and press Enter. Inside the chat:
   - `/reset` starts a new conversation.
   - `/exit`, an empty line, or end of input (Ctrl+Z then Enter on Windows) quits.

After each answer a stats line is printed:

```
[<tok/s> tok/s: <n> tokens in <s>s | prompt: <n> new tokens in <s>s, <n> reused]
```

- `tok/s` is the generation speed. It is measured over decoding only.
- `new tokens` are the prompt tokens processed this turn.
- `reused` are the prompt tokens already in the KV cache from earlier turns.

## The model in numbers

These values are read from `config.json`:

| Setting                          | Value                                          |
|----------------------------------|------------------------------------------------|
| Layers (`num_hidden_layers`)     | 28                                             |
| Hidden size                      | 1024                                           |
| MLP width (`intermediate_size`)  | 3072                                           |
| Query heads / KV heads           | 16 / 8 (grouped-query attention)               |
| Head dimension                   | 128                                            |
| Vocabulary                       | 151,936 tokens                                 |
| RMSNorm epsilon / RoPE theta     | 1e-6 / 1,000,000                               |
| Output head                      | `lm_head.weight`, stored separately (see below) |
| Stored dtype                     | bf16                                           |

`config.json` sets `tie_word_embeddings` to true, but the checkpoint stores
`lm_head.weight` and `model.embed_tokens.weight` as two separate matrices of
about 311 MB each. The code uses `lm_head.weight` when the file has it, and falls
back to the embedding matrix (the tied case) when it does not.

The chat format is ChatML. Each assistant turn starts with an empty think block
(`<think>` and `</think>` with blank lines between), which puts the model in
non-thinking mode.

## How it works

The model turns a list of token ids into a score (a logit) for each of the
151,936 vocabulary entries. The engine picks the highest logit, appends that
token, and repeats until the model emits an end-of-answer token.

```
text -> tokenizer -> token ids -> forward pass (per token) -> logits -> argmax -> next token id -> decode -> text
                                         |
                                         +-- KV cache: keys and values of every token so far, for every layer
```

### Which module needs which

```mermaid
flowchart LR
    main["main.rs<br/>CLI, chat loop, decoding"]
    config["config.rs<br/>config.json, generation_config.json"]
    weights["weights.rs<br/>model.safetensors"]
    model["model.rs<br/>CPU forward pass + KV cache"]
    ops["ops.rs<br/>CPU math kernels"]
    gpu["gpu.rs<br/>GPU forward pass (wgpu)"]
    shaders["shaders.wgsl<br/>GPU kernels"]

    main --> config
    main --> weights
    main --> model
    main --> gpu
    model --> config
    model --> weights
    model --> ops
    gpu --> config
    gpu --> weights
    gpu -- "include_str!" --> shaders
```

### One forward pass (one token)

The CPU (`model.rs`) and the GPU (`gpu.rs` + `shaders.wgsl`) compute the same
steps. On the GPU each step is one or more compute dispatches.

```
token id
  |
  v
embedding row for the token (1024 values)
  |
  v  repeat 28 times:
  |    RMSNorm
  |    Q, K, V projections (matrix x vector)
  |    RMSNorm on each query head and each key head (Qwen3-specific)
  |    RoPE: rotate Q and K by an angle that depends on the position
  |    append K and V to the KV cache at this position
  |    attention: query heads over all cached positions (16 Q heads share 8 KV heads)
  |    output projection, add to residual
  |    RMSNorm
  |    SwiGLU MLP: down( silu(gate) * up ), add to residual
  |
  v  only when logits are needed
final RMSNorm, then multiply by the output head (lm_head.weight)
  |
  v
151,936 logits
```

Prompt tokens that are not the last one skip the final step, so no logits are
computed for them.

## Step by step

### A. Startup (once)

`main.rs` `main()` calls `Engine::load`.

1. `main` reads the arguments (`--cpu`, `--help`, model directory).
2. `config.rs` parses `config.json` into `ModelConfig` and `generation_config.json`
   into the stop-token ids.
3. The tokenizer loads `tokenizer.json`.
4. The backend is chosen:
   - **`--cpu`:** `weights.rs` reads `model.safetensors`. `model.rs` converts every
     tensor to f32 and builds the 28 layers. The KV cache starts empty.
   - **GPU (default):** `weights.rs` reads the file. `gpu.rs` creates a wgpu device,
     uploads the bf16 matrices and f32 norms to VRAM, precomputes the RoPE table,
     allocates the KV cache for 4096 positions, compiles the seven entry points of
     `shaders.wgsl`, and records the dispatch list (17 per layer, plus the embedding
     and the output head). Bind groups are built once here.
   - If GPU setup fails for any reason, `main.rs` prints `GPU unavailable (...);
     falling back to CPU` and loads the CPU path.
5. `interactive` starts the prompt loop with an empty `Chat`.

### B. Each line you type

`main.rs` `interactive` calls `Engine::chat_turn`.

```mermaid
flowchart TD
    A["read a line"] --> B{"/reset, /exit or empty?"}
    B -- "/reset" --> R["clear Chat"] --> A
    B -- "/exit or empty" --> Z["quit"]
    B -- "text" --> C["wrap in ChatML<br/>build full = history + new turn"]
    C --> D["tokenize full"]
    D --> E["reused = common prefix with chat.cached<br/>(at most len - 1)"]
    E --> F{"context budget left?"}
    F -- "no" --> ERR["print error: type /reset"] --> A
    F -- "yes" --> G["backend.truncate(reused)<br/>cap max_new to budget"]
    G --> H["prefill: forward each new prompt token<br/>logits only for the last one"]
    H --> I{"next = argmax(logits)<br/>EOS or max_new reached?"}
    I -- "no" --> I2["append next<br/>forward(next) with logits"] --> I
    I -- "yes" --> J["decode generated ids to text<br/>chat.cached = ids + generated<br/>chat.history = full + answer + end token"]
    J --> K["print answer and stats"] --> A
```

Numbered, for reference:

1. Handle `/reset`, `/exit`, and the empty line (`main.rs`).
2. Wrap the text in ChatML and build the full text as history plus the new turn (`main.rs`).
3. Tokenize the whole text (`tokenizers`).
4. Find how many leading tokens already match what the KV cache holds: `reused`.
   The last token is always processed so there are logits to sample from (`main.rs`).
5. Check the context budget. On the GPU a conversation may not exceed 4096 tokens.
   Cap `max_new` (256 in `main.rs`) to what fits (`main.rs`).
6. Roll the backend back to `reused` positions with `truncate`
   (`model.rs` `KvCache::truncate`, `gpu.rs` `GpuModel::truncate`).
7. Prefill: run the forward pass for each new prompt token (`model.rs` or `gpu.rs`).
8. Decode greedily: `argmax` over the logits (`main.rs`). Stop on an end-of-answer
   id from `generation_config.json`. Otherwise feed the token back in and repeat.
9. Decode the generated ids to text and store the new state: `chat.cached` holds
   the prompt and answer ids, `chat.history` holds the full text (`main.rs`).
10. Print the answer and the stats line (`main.rs` `print_result`).

### C. Each token inside the forward pass

- **CPU:** `model.rs` `Qwen3::forward` calls the `ops.rs` functions (`matvec`,
  `rms_norm`, `apply_rope`, `softmax`, `silu`) in the order shown above.
- **GPU:** `gpu.rs` `GpuModel::forward` writes `(pos, token)` into a small uniform
  buffer, encodes every dispatch into one command buffer, and submits it. Each
  dispatch runs one kernel from `shaders.wgsl`. If logits are needed, the 151,936
  floats (about 0.6 MB) are copied to a staging buffer and read back. `argmax`
  then runs on the CPU.

## What each file does

### `main.rs`: entry point and chat loop

- **Why it exists:** it is the only part that talks to the user, and it owns the
  conversation.
- **What it does:**
  - Parses the arguments and picks the default model directory (`src/qwen3/qwen3_0.6B`).
  - `Engine::load` loads the configs and tokenizer, then creates the CPU or GPU
    backend. It falls back from GPU to CPU if the GPU fails.
  - `Backend` is an enum that lets the rest of the code call `forward`, `truncate`
    and `max_ctx` without caring which backend is active.
  - `Chat` holds the conversation as text (`history`) and as token ids (`cached`).
  - `Engine::chat_turn` does the work of section B: ChatML, prefix reuse, prefill,
    greedy decoding, and the stop conditions.
  - `interactive` is the prompt loop. `print_result` prints the answer and stats.
  - `argmax` picks the most likely next token.

### `config.rs`: model settings

- **Why it exists:** the model's shape (layers, widths, head counts, epsilon, RoPE
  theta) lives in `config.json`. The rest of the code needs these as typed numbers,
  not JSON lookups.
- **What it does:**
  - `ModelConfig` deserialises `config.json`. `head_dim()` falls back to
    `hidden_size / num_attention_heads` when `head_dim` is missing.
  - `GenerationConfig` reads `eos_token_id`, which may be one number or a list, into
    `eos_token_ids`. For this model these are `151645` (`<|im_end|>`) and `151643`.
  - It does not read the sampling settings (temperature, top-k, top-p). Decoding is
    always greedy.

### `weights.rs`: loading tensors from the file

- **Why it exists:** the weights are in one `.safetensors` file in bf16, and the
  backends need them in different forms. Something has to find each tensor by name,
  check its shape, and convert it.
- **What it does:**
  - `Weights::load` reads the whole file and copies each tensor into a map keyed by name.
  - `take(name, shape)` removes a tensor, checks its shape, and returns f32. bf16 is
    widened by a bit shift. This is used by the CPU path and for the GPU norms.
  - `take_bf16_bytes(name, shape)` returns the raw bf16 bytes for upload to VRAM. It
    fails if the tensor is not bf16.
  - `contains(name)` tells the code whether the file has its own `lm_head.weight`. If it does not, the embedding matrix is reused as the output head.
  - Taking a tensor removes it from the map, so each tensor is held only once after loading.

### `model.rs`: CPU forward pass and KV cache

- **Why it exists:** a plain-Rust reference implementation. It is slower than the GPU
  but easy to read. It is the fallback when there is no GPU, and the GPU output is
  checked against it.
- **What it does:**
  - `Layer` holds the f32 weights of one transformer block.
  - `Qwen3::load` takes every tensor by name, checks shapes, and sets `lm_head` to
    `None` when the file has no `lm_head.weight`. The embedding matrix then serves as the output head.
  - `KvCache` keeps keys and values per layer in flat buffers, laid out as
    `[position][kv_head][head_dim]`. It supports `len()` and `truncate()`.
  - `Qwen3::forward(cache, token, want_logits)` runs one token through all layers,
    appends its K and V to the cache, and returns logits only when asked.
  - Contains an ignored test that loads the real weights and runs one token.

### `ops.rs`: CPU math kernels

- **Why it exists:** the small building blocks used by `model.rs`, kept apart so the
  forward pass reads like the algorithm. The GPU equivalents are in `shaders.wgsl`.
- **What it does:**
  - `matvec(W, rows, cols, x, out)`: matrix times vector for a row-major matrix. Rows
    are split across threads with rayon. This is most of the compute.
  - `dot`: dot product used by `matvec` and attention.
  - `rms_norm`: `x / sqrt(mean(x^2) + eps) * weight`. It does not subtract the mean.
  - `silu`: `x * sigmoid(x)`, the gate activation of the MLP.
  - `softmax`: subtracts the maximum first for numerical stability.
  - `apply_rope`: rotary position embedding. Each pair `(x[i], x[i + half])` is rotated
    by `pos * theta^(-2i / head_dim)`. Attention then depends on relative distance.
  - Unit tests: matvec on a 2x2 example, RMSNorm, softmax sums to 1, RoPE is the
    identity at position 0, and RoPE preserves the vector norm.

### `gpu.rs`: GPU forward pass with wgpu

- **Why it exists:** the same forward pass on the GPU. The weights and the KV cache
  stay in VRAM, so each token needs only a small upload and the logits come back.
  wgpu uses Vulkan or DX12 on Windows.
- **What it does:**
  - `init_device` picks a high-performance adapter and requests its full limits. The
    embedding matrix is about 300 MB as one binding, so the default limits are too small.
  - `GpuModel::load`:
    - uploads matrices as raw bf16 and norms as f32;
    - allocates a K and a V buffer per layer for `MAX_CTX = 4096` positions (about 0.9 GB in total);
    - allocates scratch buffers and the RoPE table (cos and sin for every position);
    - compiles the seven pipelines;
    - records the dispatches for the embedding and layers (`body`) and for the output
      head (`head`), each with its bind group.
  - `GpuModel::forward` writes `(pos, token)` to a uniform buffer, records `body`
    (and `head` if logits are needed) in one compute pass, submits it, and reads back
    the logits if requested. Then it advances `pos`.
  - `truncate(len)` moves `pos` back. Old cache entries are overwritten later, not cleared.
  - Contains an ignored test that compares GPU logits with the CPU path over six tokens
    (maximum difference below `1e-2`, and the same argmax).

### `shaders.wgsl`: GPU kernels

- **Why it exists:** the GPU code that does the arithmetic. Each `@compute` function
  is one kernel that wgpu launches.
- **Shared layout:** every kernel uses the same bind group:
  - binding 0, `P`: four u32 constants per dispatch (sizes, epsilon bits, flags);
  - binding 1, `D`: per-token values, `pos` and `token`;
  - bindings 2 to 6, `S0` to `S4`: f32 activation and scratch buffers;
  - binding 7, `W`: packed bf16 weights (two values per u32), read-only.
- **Kernels:**

  | Entry point     | What it computes                                                                                                            |
  |-----------------|-----------------------------------------------------------------------------------------------------------------------------|
  | `k_embed`       | Copies the embedding row for `token` into the activation vector.                                                            |
  | `k_rms_norm`    | RMSNorm, one workgroup per vector (a whole hidden vector, or one head). The sum of squares is reduced in workgroup memory.   |
  | `k_matvec`      | `y = W x`, one workgroup of 256 threads per output row. With `P.d == 1` it writes straight into the V cache at `pos`.        |
  | `k_rope`        | Rotary embedding from the precomputed cos and sin table at `pos`. With `P.d == 1` it writes into the K cache.               |
  | `k_attention`   | Attention for one query head per workgroup over the `pos + 1` cached positions: scores, max, exp, sum, then the weighted sum of V. The KV head is `h / (nh / nkv)`. |
  | `k_silu_mul`    | `silu(gate) * up`.                                                                                                          |
  | `k_add`         | Residual add, `x += y`.                                                                                                     |

  Attention is causal without a mask, because only positions up to `pos` are in the cache.

## Conversation memory (KV cache reuse)

Each processed token leaves a key and a value in the KV cache. The next turn does
not need to recompute them. `Chat` stores two things:

- `history`: the ChatML text of the whole conversation so far.
- `cached`: the token ids the KV cache currently holds for that text.

Each turn:

1. Tokenize `history` plus the new turn.
2. Find the longest prefix that is the same in `cached` and in the new ids.
3. Roll the cache back to that prefix (`truncate`).
4. Process only the new suffix (prefill), then generate.

The prefix is capped at `len - 1` so the last token is always processed and produces logits.

The reuse can be smaller than the previous turn for two reasons:

- The end-of-answer token (`<|im_end|>`) is never fed to the model, so it is processed again next turn.
- The answer is re-tokenized from its text. If the tokenizer splits it differently from
  how the model generated it, reuse stops at the first difference and the rest is
  processed again. The output is still correct, just slower.

`/reset` clears `Chat`. The old cache entries are overwritten as new tokens arrive.

## Limits and caveats

- **Context window (GPU):** 4096 tokens in total, counting history, prompt and answer.
  When the conversation is full the turn fails with `conversation is full ...`. Use
  `/reset`. Answers near the limit are cut short. The CPU path has no fixed limit in
  the code, but each token attends over every cached position, so it slows down as the
  conversation grows.
- **Answer length:** each answer is capped at 256 new tokens (`interactive(&mut engine, 256)`
  in `main.rs`). Longer answers stop mid-sentence.
- **Greedy decoding only:** the model always picks the most likely token, so the same
  conversation gives the same answer. The sampling values in `generation_config.json`
  (temperature 0.6, top-k 20, top-p 0.95) are not used.
- **Prefill is one token at a time:** each prompt token is its own GPU submission, with no batching.
  A long prompt takes time before the first word appears.
- **No system prompt**, and always non-thinking mode.
- **Memory at load:** `Weights::load` reads the whole safetensors file and then copies each
  tensor, so peak RAM is about twice the file size (roughly 3 GB), for both backends.
- **bf16 on the GPU:** matrices must be bf16. Otherwise the GPU setup fails and the code falls back to the CPU.
- **Only Qwen3-0.6B is covered here.** The dimensions come from `config.json`, but
  other sizes have not been checked against this code.
- **Usage text:** the `--help` text says the default is `models/qwen3_0.6B`. The real
  default is `src/qwen3/qwen3_0.6B` (`DEFAULT_MODEL_DIR` in `main.rs`).

## Tests

```bash
# Unit tests (ops.rs, weights.rs). No model files needed.
cargo test

# Ignored tests that need the model files. Needs about 3 GB RAM.
# model.rs loads the real weights and runs one token. gpu.rs needs a GPU.
QWEN3_MODEL_DIR=src/qwen3/qwen3_0.6B cargo test --release -- --ignored
```

In PowerShell, set the variable with `$env:QWEN3_MODEL_DIR="src/qwen3/qwen3_0.6B"` first.

To run only the GPU-versus-CPU comparison, with its output:

```bash
QWEN3_MODEL_DIR=src/qwen3/qwen3_0.6B cargo test --release -- --ignored --nocapture gpu
```

## File layout

```
src/qwen3/
├── main.rs         entry point, chat loop, Engine, greedy decoding
├── config.rs       config.json and generation_config.json
├── weights.rs      loads model.safetensors, converts tensors
├── model.rs        CPU forward pass and KV cache
├── ops.rs          CPU math kernels (matvec, RMSNorm, RoPE, softmax, SiLU)
├── gpu.rs          GPU forward pass (wgpu), buffers and dispatch list
├── shaders.wgsl    GPU compute kernels
├── README.md       this file
└── qwen3_0.6B/     model files (git-ignored)
```
