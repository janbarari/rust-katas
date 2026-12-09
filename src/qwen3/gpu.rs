//! GPU backend. The Qwen3 forward pass runs as wgpu compute shaders (Vulkan or
//! DX12 on Windows). Weights and the KV cache stay in VRAM; per token we submit
//! one command buffer and read back only the logits.
//!
//! Matrix weights are kept in bf16 in VRAM (half the memory traffic of f32,
//! which is what limits decoding speed). Norm weights and activations are f32.

use crate::config::ModelConfig;
use crate::weights::Weights;
use anyhow::{bail, Context, Result};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    Device, MapMode, PipelineLayoutDescriptor, PollType, Queue, ShaderStages,
};

/// Maximum sequence length (prompt + generated tokens) the GPU KV cache holds.
pub const MAX_CTX: usize = 4096;

const WG: u32 = 256;

// Indices into the pipeline table; must match ENTRY_POINTS.
const K_EMBED: usize = 0;
const K_RMS_NORM: usize = 1;
const K_MATVEC: usize = 2;
const K_ROPE: usize = 3;
const K_ATTENTION: usize = 4;
const K_SILU_MUL: usize = 5;
const K_ADD: usize = 6;
const ENTRY_POINTS: [&str; 7] = [
    "k_embed",
    "k_rms_norm",
    "k_matvec",
    "k_rope",
    "k_attention",
    "k_silu_mul",
    "k_add",
];

struct Op {
    kernel: usize,
    bind: BindGroup,
    groups: [u32; 3],
}

pub struct GpuModel {
    device: Device,
    queue: Queue,
    pipes: Vec<ComputePipeline>,
    /// Dispatches for embedding and all transformer layers.
    body: Vec<Op>,
    /// Dispatches for the final norm and output projection.
    head: Vec<Op>,
    dyn_buf: Buffer,
    logits: Buffer,
    staging: Buffer,
    vocab: usize,
    pos: u32,
    pub adapter_name: String,
}

fn ceil_div(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}

/// One workgroup per output row; rows are split over x and y to stay under
/// the 65535-per-dimension dispatch limit.
fn matvec_groups(rows: u32) -> [u32; 3] {
    [rows.min(65535), ceil_div(rows, 65535), 1]
}

fn upload_f32(device: &Device, data: &[f32], label: &str) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    })
}

/// Uploads raw bf16 bytes unchanged. The shader reads them as packed u32 words.
fn upload_bf16(device: &Device, bytes: &[u8], label: &str) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    })
}

fn scratch(device: &Device, floats: usize, label: &str) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: (floats * 4) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn init_device() -> Result<(Device, Queue, String)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .context("no GPU adapter found (is the Vulkan or DX12 driver installed?)")?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("qwen3"),
        // Weights are single bindings of up to ~300 MB; take the adapter's
        // full limits so large storage bindings are allowed.
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .context("requesting GPU device")?;
    Ok((device, queue, format!("{} ({:?})", info.name, info.backend)))
}

/// Builds dispatches that all share one bind group layout (see shaders.wgsl).
struct Builder<'a> {
    device: &'a Device,
    layout: &'a BindGroupLayout,
    dyn_buf: &'a Buffer,
    ops: Vec<Op>,
}

impl Builder<'_> {
    /// `bufs` are the storage slots: indices 0..5 are S0..S4 (f32 activations),
    /// index 5 is W (packed bf16 weights). `None` slots get a throwaway buffer.
    fn push(&mut self, kernel: usize, params: [u32; 4], bufs: [Option<&Buffer>; 6], groups: [u32; 3]) {
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&params),
            usage: BufferUsages::UNIFORM,
        });
        let mut owned = Vec::new();
        for b in &bufs {
            if b.is_none() {
                owned.push(self.device.create_buffer(&BufferDescriptor {
                    label: None,
                    size: 4,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
            }
        }
        let mut owned_iter = owned.iter();
        let slots: Vec<&Buffer> = bufs
            .iter()
            .map(|b| match b {
                Some(buf) => *buf,
                None => owned_iter.next().expect("one dummy per empty slot"),
            })
            .collect();

        let mut entries = vec![
            BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: self.dyn_buf.as_entire_binding() },
        ];
        for (i, slot) in slots.iter().enumerate() {
            entries.push(BindGroupEntry {
                binding: 2 + i as u32,
                resource: slot.as_entire_binding(),
            });
        }
        let bind = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: self.layout,
            entries: &entries,
        });
        self.ops.push(Op { kernel, bind, groups });
    }
}

impl GpuModel {
    pub fn load(cfg: &ModelConfig, w: &mut Weights) -> Result<Self> {
        let (device, queue, adapter_name) = init_device()?;

        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let half = hd / 2;
        let eps = cfg.rms_norm_eps.to_bits();

        // ---- weights (moved to VRAM one tensor at a time)
        let embed = upload_bf16(
            &device,
            &w.take_bf16_bytes("model.embed_tokens.weight", &[vocab, h])?,
            "embed",
        );
        // Tied output head: when the file has no separate lm_head, the embedding
        // matrix is the output projection.
        let lm_head_own = if w.contains("lm_head.weight") {
            Some(upload_bf16(
                &device,
                &w.take_bf16_bytes("lm_head.weight", &[vocab, h])?,
                "lm_head",
            ))
        } else {
            None
        };
        let lm_head = lm_head_own.as_ref().unwrap_or(&embed);

        struct LayerBufs {
            input_norm: Buffer,
            q: Buffer,
            k: Buffer,
            v: Buffer,
            o: Buffer,
            q_norm: Buffer,
            k_norm: Buffer,
            post_norm: Buffer,
            gate: Buffer,
            up: Buffer,
            down: Buffer,
        }
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(LayerBufs {
                input_norm: upload_f32(&device, &w.take(&format!("{p}.input_layernorm.weight"), &[h])?, "in_norm"),
                q: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.self_attn.q_proj.weight"), &[q_dim, h])?, "q"),
                k: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.self_attn.k_proj.weight"), &[kv_dim, h])?, "k"),
                v: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.self_attn.v_proj.weight"), &[kv_dim, h])?, "v"),
                o: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.self_attn.o_proj.weight"), &[h, q_dim])?, "o"),
                q_norm: upload_f32(&device, &w.take(&format!("{p}.self_attn.q_norm.weight"), &[hd])?, "q_norm"),
                k_norm: upload_f32(&device, &w.take(&format!("{p}.self_attn.k_norm.weight"), &[hd])?, "k_norm"),
                post_norm: upload_f32(&device, &w.take(&format!("{p}.post_attention_layernorm.weight"), &[h])?, "post_norm"),
                gate: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?, "gate"),
                up: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?, "up"),
                down: upload_bf16(&device, &w.take_bf16_bytes(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?, "down"),
            });
        }
        let final_norm = upload_f32(&device, &w.take("model.norm.weight", &[h])?, "final_norm");

        // ---- KV cache, scratch, and RoPE table
        let k_cache: Vec<Buffer> = (0..cfg.num_hidden_layers)
            .map(|_| scratch(&device, MAX_CTX * kv_dim, "k_cache"))
            .collect();
        let v_cache: Vec<Buffer> = (0..cfg.num_hidden_layers)
            .map(|_| scratch(&device, MAX_CTX * kv_dim, "v_cache"))
            .collect();
        let x = scratch(&device, h, "x");
        let xn = scratch(&device, h, "xn");
        let q_raw = scratch(&device, q_dim, "q_raw");
        let k_raw = scratch(&device, kv_dim, "k_raw");
        let q_n = scratch(&device, q_dim, "q_n");
        let k_n = scratch(&device, kv_dim, "k_n");
        let q_r = scratch(&device, q_dim, "q_r");
        let attn = scratch(&device, q_dim, "attn");
        let scores = scratch(&device, nh * MAX_CTX, "scores");
        let proj = scratch(&device, h, "proj");
        let gate = scratch(&device, inter, "gate_out");
        let up = scratch(&device, inter, "up_out");
        let act = scratch(&device, inter, "act");
        let down = scratch(&device, h, "down");
        let logits = scratch(&device, vocab, "logits");
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("logits_staging"),
            size: (vocab * 4) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // [pos][cos(half), sin(half)] for every position.
        let mut rope = vec![0f32; MAX_CTX * 2 * half];
        for p in 0..MAX_CTX {
            for i in 0..half {
                let freq = (cfg.rope_theta as f64).powf(-(2.0 * i as f64) / hd as f64);
                let ang = p as f64 * freq;
                rope[p * 2 * half + i] = ang.cos() as f32;
                rope[p * 2 * half + half + i] = ang.sin() as f32;
            }
        }
        let rope_tab = upload_f32(&device, &rope, "rope");

        // ---- pipelines
        let dyn_buf = device.create_buffer(&BufferDescriptor {
            label: Some("dyn"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |binding, read_only| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("qwen3_layout"),
            entries: &[
                uniform(0),
                uniform(1),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("qwen3_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qwen3_kernels"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let pipes: Vec<ComputePipeline> = ENTRY_POINTS
            .iter()
            .map(|name| {
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();

        // ---- dispatch list. Slot order: S0..S4, W.
        let mut b = Builder { device: &device, layout: &layout, dyn_buf: &dyn_buf, ops: Vec::new() };
        let elem = |n: usize| [ceil_div(n as u32, WG), 1, 1];

        b.push(K_EMBED, [h as u32, 0, 0, 0], [None, Some(&x), None, None, None, Some(&embed)], elem(h));
        for (li, l) in layers.iter().enumerate() {
            // Attention
            b.push(K_RMS_NORM, [h as u32, 1, eps, 0], [Some(&x), Some(&l.input_norm), Some(&xn), None, None, None], [1, 1, 1]);
            b.push(K_MATVEC, [q_dim as u32, h as u32, 0, 0], [None, Some(&xn), Some(&q_raw), None, None, Some(&l.q)], matvec_groups(q_dim as u32));
            b.push(K_MATVEC, [kv_dim as u32, h as u32, 0, 0], [None, Some(&xn), Some(&k_raw), None, None, Some(&l.k)], matvec_groups(kv_dim as u32));
            // V goes straight into the cache at the current position.
            b.push(K_MATVEC, [kv_dim as u32, h as u32, 0, 1], [None, Some(&xn), Some(&v_cache[li]), None, None, Some(&l.v)], matvec_groups(kv_dim as u32));
            b.push(K_RMS_NORM, [hd as u32, nh as u32, eps, 0], [Some(&q_raw), Some(&l.q_norm), Some(&q_n), None, None, None], [nh as u32, 1, 1]);
            b.push(K_RMS_NORM, [hd as u32, nkv as u32, eps, 0], [Some(&k_raw), Some(&l.k_norm), Some(&k_n), None, None, None], [nkv as u32, 1, 1]);
            b.push(K_ROPE, [nh as u32, hd as u32, 0, 0], [Some(&q_n), Some(&q_r), Some(&rope_tab), None, None, None], elem(nh * half));
            b.push(K_ROPE, [nkv as u32, hd as u32, 0, 1], [Some(&k_n), Some(&k_cache[li]), Some(&rope_tab), None, None, None], elem(nkv * half));
            b.push(K_ATTENTION, [nh as u32, nkv as u32, hd as u32, 0], [Some(&q_r), Some(&k_cache[li]), Some(&v_cache[li]), Some(&scores), Some(&attn), None], [nh as u32, 1, 1]);
            b.push(K_MATVEC, [h as u32, q_dim as u32, 0, 0], [None, Some(&attn), Some(&proj), None, None, Some(&l.o)], matvec_groups(h as u32));
            b.push(K_ADD, [h as u32, 0, 0, 0], [Some(&x), Some(&proj), None, None, None, None], elem(h));
            // MLP
            b.push(K_RMS_NORM, [h as u32, 1, eps, 0], [Some(&x), Some(&l.post_norm), Some(&xn), None, None, None], [1, 1, 1]);
            b.push(K_MATVEC, [inter as u32, h as u32, 0, 0], [None, Some(&xn), Some(&gate), None, None, Some(&l.gate)], matvec_groups(inter as u32));
            b.push(K_MATVEC, [inter as u32, h as u32, 0, 0], [None, Some(&xn), Some(&up), None, None, Some(&l.up)], matvec_groups(inter as u32));
            b.push(K_SILU_MUL, [inter as u32, 0, 0, 0], [Some(&gate), Some(&up), Some(&act), None, None, None], elem(inter));
            b.push(K_MATVEC, [h as u32, inter as u32, 0, 0], [None, Some(&act), Some(&down), None, None, Some(&l.down)], matvec_groups(h as u32));
            b.push(K_ADD, [h as u32, 0, 0, 0], [Some(&x), Some(&down), None, None, None, None], elem(h));
        }
        let body_len = b.ops.len();
        b.push(K_RMS_NORM, [h as u32, 1, eps, 0], [Some(&x), Some(&final_norm), Some(&xn), None, None, None], [1, 1, 1]);
        b.push(K_MATVEC, [vocab as u32, h as u32, 0, 0], [None, Some(&xn), Some(&logits), None, None, Some(lm_head)], matvec_groups(vocab as u32));
        let mut ops = b.ops;
        let head = ops.split_off(body_len);

        Ok(Self {
            device,
            queue,
            pipes,
            body: ops,
            head,
            dyn_buf,
            logits,
            staging,
            vocab,
            pos: 0,
            adapter_name,
        })
    }

    /// Keeps the first `len` cached positions; later ones are overwritten by
    /// the next tokens.
    pub fn truncate(&mut self, len: usize) {
        self.pos = len.min(self.pos as usize) as u32;
    }

    /// Processes one token at the next position. Returns logits if `want_logits`.
    pub fn forward(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>> {
        if self.pos as usize >= MAX_CTX {
            bail!("sequence exceeds the GPU context limit of {MAX_CTX} tokens");
        }
        self.queue
            .write_buffer(&self.dyn_buf, 0, bytemuck::cast_slice(&[self.pos, token, 0, 0]));

        let mut enc = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: Some("forward") });
        {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                label: Some("forward"),
                timestamp_writes: None,
            });
            let mut run = |ops: &[Op]| {
                for op in ops {
                    pass.set_pipeline(&self.pipes[op.kernel]);
                    pass.set_bind_group(0, &op.bind, &[]);
                    pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
                }
            };
            run(&self.body);
            if want_logits {
                run(&self.head);
            }
        }
        let bytes = (self.vocab * 4) as u64;
        if want_logits {
            enc.copy_buffer_to_buffer(&self.logits, 0, &self.staging, 0, bytes);
        }
        self.queue.submit(Some(enc.finish()));
        self.pos += 1;

        if !want_logits {
            return Ok(None);
        }
        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(PollType::wait_indefinitely())?;
        rx.recv()?.context("mapping logits buffer")?;
        let logits = {
            let view = slice.get_mapped_range()?;
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        self.staging.unmap();
        Ok(Some(logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{KvCache, Qwen3};
    use std::path::PathBuf;

    /// Compares GPU logits with the CPU reference over a short token sequence.
    /// Run with: QWEN3_MODEL_DIR=<dir> cargo test --release -- --ignored --nocapture gpu
    #[test]
    #[ignore = "needs QWEN3_MODEL_DIR and a GPU"]
    fn gpu_logits_match_cpu() {
        let dir = PathBuf::from(std::env::var("QWEN3_MODEL_DIR").unwrap());
        let cfg = ModelConfig::load(&dir).unwrap();
        let path = dir.join("model.safetensors");

        let mut w_cpu = Weights::load(&path).unwrap();
        let cpu = Qwen3::load(&cfg, &mut w_cpu).unwrap();
        drop(w_cpu);
        let mut cache = KvCache::new(&cfg);

        let mut w_gpu = Weights::load(&path).unwrap();
        let mut gpu = GpuModel::load(&cfg, &mut w_gpu).unwrap();
        println!("adapter: {}", gpu.adapter_name);

        let tokens = [151644u32, 872, 198, 9707, 11, 151645];
        for &tok in &tokens {
            let c = cpu.forward(&mut cache, tok, true).unwrap();
            let g = gpu.forward(tok, true).unwrap().unwrap();
            let max_diff = c.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("token {tok}: max |cpu - gpu| = {max_diff:.6}");
            assert!(max_diff < 1e-2, "logits diverge: {max_diff}");
            assert_eq!(crate::argmax(&c), crate::argmax(&g), "argmax differs");
        }
    }
}
