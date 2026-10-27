//! GPU backend. The Qwen3 forward pass runs as wgpu compute shaders (Vulkan or
//! DX12 on Windows). Weights and the KV cache stay in VRAM; per token we submit
//! one command buffer per decode step or bounded command buffers for prompt
//! prefill. Only the next token ID is read back.
//!
//! Matrix weights are kept in bf16 in VRAM (half the memory traffic of f32,
//! which is what limits decoding speed). Norm weights and activations are f32.

use crate::config::ModelConfig;
use crate::weights::Weights;
use anyhow::{bail, Context, Result};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    Device, MapMode, PipelineLayoutDescriptor, PollType, Queue, ShaderStages,
};

const WG: u32 = 256;
const ATT_CHUNK: u32 = 128;
const PREFILL_BATCH: usize = 32;
const INITIAL_CACHE_CAPACITY: usize = 128;

// Indices into the pipeline table; must match ENTRY_POINTS.
const K_EMBED: usize = 0;
const K_RMS_NORM: usize = 1;
const K_MATVEC: usize = 2;
const K_ROPE: usize = 3;
const K_ATTENTION: usize = 4;
const K_MLP_GATE_UP: usize = 5;
const K_ADD: usize = 6;
const K_ATTENTION_REDUCE: usize = 7;
const K_ARGMAX_LOCAL: usize = 8;
const K_ARGMAX_FINAL: usize = 9;
const ENTRY_POINTS: [&str; 10] = [
    "k_embed",
    "k_rms_norm",
    "k_matvec",
    "k_rope",
    "k_attention",
    "k_mlp_gate_up",
    "k_add",
    "k_attention_reduce",
    "k_argmax_local",
    "k_argmax_final",
];

struct Op {
    kernel: usize,
    bind: BindGroup,
    groups: [u32; 3],
    params: Buffer,
    dyn_buf: Buffer,
    buffers: [Buffer; 6],
}

fn create_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    dyn_buf: &Buffer,
    params: &Buffer,
    buffers: &[Buffer; 6],
) -> BindGroup {
    let mut entries = vec![
        BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
        BindGroupEntry {
            binding: 1,
            resource: BindingResource::Buffer(BufferBinding {
                buffer: dyn_buf,
                offset: 0,
                size: std::num::NonZeroU64::new(16),
            }),
        },
    ];
    for (i, slot) in buffers.iter().enumerate() {
        entries.push(BindGroupEntry {
            binding: 2 + i as u32,
            resource: slot.as_entire_binding(),
        });
    }
    device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

fn substitute_buffer(buffer: &Buffer, replacements: &[(Buffer, Buffer)]) -> Buffer {
    replacements
        .iter()
        .find(|(old, _)| old == buffer)
        .map_or_else(|| buffer.clone(), |(_, new)| new.clone())
}

impl Op {
    fn rebind(
        &mut self,
        device: &Device,
        layout: &BindGroupLayout,
        dyn_buf: &Buffer,
        replacements: &[(Buffer, Buffer)],
    ) {
        self.dyn_buf = dyn_buf.clone();
        self.buffers = std::array::from_fn(|i| substitute_buffer(&self.buffers[i], replacements));
        self.bind = create_bind_group(device, layout, &self.dyn_buf, &self.params, &self.buffers);
    }
}

pub struct GpuModel {
    device: Device,
    queue: Queue,
    pipes: Vec<ComputePipeline>,
    layout: BindGroupLayout,
    /// Dispatches for embedding and all transformer layers.
    body: Vec<Op>,
    /// Dispatches for the final norm and output projection.
    head: Vec<Op>,
    dyn_buf: Buffer,
    dyn_stride: u64,
    k_cache: Vec<Buffer>,
    v_cache: Vec<Buffer>,
    attn_partials: Buffer,
    cache_capacity: usize,
    max_ctx: usize,
    kv_dim: usize,
    num_attention_heads: usize,
    head_dim: usize,
    token_id: Buffer,
    staging: Buffer,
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
        let slots = std::array::from_fn(|i| match bufs[i] {
            Some(buf) => buf.clone(),
            None => self.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 4,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        });
        let bind = create_bind_group(self.device, self.layout, self.dyn_buf, &params_buf, &slots);
        self.ops.push(Op {
            kernel,
            bind,
            groups,
            params: params_buf,
            dyn_buf: self.dyn_buf.clone(),
            buffers: slots,
        });
    }
}

impl GpuModel {
    pub fn load(cfg: &ModelConfig, w: &mut Weights) -> Result<Self> {
        let (device, queue, adapter_name) = init_device()?;

        let configured_max_ctx = cfg.max_position_embeddings;
        if configured_max_ctx == 0 || configured_max_ctx > u32::MAX as usize {
            bail!("invalid model context length: {configured_max_ctx}");
        }

        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let bytes_per_position = kv_dim.checked_mul(4).context("KV cache size overflow")?;
        if bytes_per_position == 0 {
            bail!("model KV cache dimensions must be nonzero");
        }
        let adapter_max_ctx = device.limits().max_storage_buffer_binding_size as usize
            / bytes_per_position;
        if adapter_max_ctx == 0 {
            bail!("GPU storage binding limit is too small for one KV cache position");
        }
        let max_ctx = configured_max_ctx.min(adapter_max_ctx);
        if max_ctx < configured_max_ctx {
            eprintln!(
                "GPU storage binding limit caps context at {max_ctx} tokens (model config: {configured_max_ctx})"
            );
        }
        let cache_capacity = max_ctx.min(INITIAL_CACHE_CAPACITY);
        let half = hd / 2;
        let eps = cfg.rms_norm_eps.to_bits();

        // ---- weights (moved to VRAM one tensor at a time)
        let embed = upload_bf16(
            &device,
            w.take_bf16_bytes("model.embed_tokens.weight", &[vocab, h])?,
            "embed",
        );
        // Tied output head: when the file has no separate lm_head, the embedding
        // matrix is the output projection.
        let lm_head_own = if w.contains("lm_head.weight") {
            Some(upload_bf16(
                &device,
                w.take_bf16_bytes("lm_head.weight", &[vocab, h])?,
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
            gate_up: Buffer,
            down: Buffer,
        }
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let mut gate_up_bytes = w
                .take_bf16_bytes(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?
                .to_vec();
            gate_up_bytes.extend_from_slice(
                w.take_bf16_bytes(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
            );
            layers.push(LayerBufs {
                input_norm: upload_f32(&device, &w.take(&format!("{p}.input_layernorm.weight"), &[h])?, "in_norm"),
                q: upload_bf16(&device, w.take_bf16_bytes(&format!("{p}.self_attn.q_proj.weight"), &[q_dim, h])?, "q"),
                k: upload_bf16(&device, w.take_bf16_bytes(&format!("{p}.self_attn.k_proj.weight"), &[kv_dim, h])?, "k"),
                v: upload_bf16(&device, w.take_bf16_bytes(&format!("{p}.self_attn.v_proj.weight"), &[kv_dim, h])?, "v"),
                o: upload_bf16(&device, w.take_bf16_bytes(&format!("{p}.self_attn.o_proj.weight"), &[h, q_dim])?, "o"),
                q_norm: upload_f32(&device, &w.take(&format!("{p}.self_attn.q_norm.weight"), &[hd])?, "q_norm"),
                k_norm: upload_f32(&device, &w.take(&format!("{p}.self_attn.k_norm.weight"), &[hd])?, "k_norm"),
                post_norm: upload_f32(&device, &w.take(&format!("{p}.post_attention_layernorm.weight"), &[h])?, "post_norm"),
                gate_up: upload_bf16(&device, &gate_up_bytes, "gate_up"),
                down: upload_bf16(&device, w.take_bf16_bytes(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?, "down"),
            });
        }
        let final_norm = upload_f32(&device, &w.take("model.norm.weight", &[h])?, "final_norm");

        // ---- KV cache, scratch, and RoPE table
        let k_cache: Vec<Buffer> = (0..cfg.num_hidden_layers)
            .map(|_| scratch(&device, cache_capacity * kv_dim, "k_cache"))
            .collect();
        let v_cache: Vec<Buffer> = (0..cfg.num_hidden_layers)
            .map(|_| scratch(&device, cache_capacity * kv_dim, "v_cache"))
            .collect();
        let x = scratch(&device, h, "x");
        let xn = scratch(&device, h, "xn");
        let q_raw = scratch(&device, q_dim, "q_raw");
        let k_raw = scratch(&device, kv_dim, "k_raw");
        let q_n = scratch(&device, q_dim, "q_n");
        let k_n = scratch(&device, kv_dim, "k_n");
        let q_r = scratch(&device, q_dim, "q_r");
        let attn = scratch(&device, q_dim, "attn");
        let attn_partials = scratch(
            &device,
            nh * cache_capacity.div_ceil(ATT_CHUNK as usize) * (hd + 2),
            "attn_partials",
        );
        let proj = scratch(&device, h, "proj");
        let act = scratch(&device, inter, "act");
        let down = scratch(&device, h, "down");
        let logits = scratch(&device, vocab, "logits");
        let argmax_partials = ceil_div(vocab as u32, WG) as usize;
        let argmax_values = scratch(&device, argmax_partials, "argmax_values");
        let argmax_indices = scratch(&device, argmax_partials, "argmax_indices");
        let token_id = scratch(&device, 1, "argmax_token_id");
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("token_id_staging"),
            size: 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // [pos][cos(half), sin(half)] for every position.
        let mut rope = vec![0f32; max_ctx * 2 * half];
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| (cfg.rope_theta as f64).powf(-(2.0 * i as f64) / hd as f64))
            .collect();
        for p in 0..max_ctx {
            for i in 0..half {
                let ang = p as f64 / cfg.rope_scaling_factor * inv_freq[i];
                let (sin, cos) = ang.sin_cos();
                rope[p * 2 * half + i] = cos as f32;
                rope[p * 2 * half + half + i] = sin as f32;
            }
        }
        let rope_tab = upload_f32(&device, &rope, "rope");

        // ---- pipelines
        let dyn_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let dyn_stride = 16u64.div_ceil(dyn_alignment) * dyn_alignment;
        let dyn_buf = device.create_buffer(&BufferDescriptor {
            label: Some("dyn"),
            size: dyn_stride * cache_capacity as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: binding == 1,
                min_binding_size: (binding == 1).then(|| std::num::NonZeroU64::new(16).unwrap()),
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
            b.push(K_ATTENTION, [nh as u32, nkv as u32, hd as u32, 0], [Some(&q_r), Some(&k_cache[li]), Some(&v_cache[li]), Some(&attn_partials), Some(&attn), None], [nh as u32, ceil_div(cache_capacity as u32, ATT_CHUNK), 1]);
            b.push(K_ATTENTION_REDUCE, [nh as u32, nkv as u32, hd as u32, 0], [None, None, None, Some(&attn_partials), Some(&attn), None], [nh as u32, 1, 1]);
            b.push(K_MATVEC, [h as u32, q_dim as u32, 0, 0], [None, Some(&attn), Some(&proj), None, None, Some(&l.o)], matvec_groups(h as u32));
            b.push(K_ADD, [h as u32, 0, 0, 0], [Some(&x), Some(&proj), None, None, None, None], elem(h));
            // MLP
            b.push(K_RMS_NORM, [h as u32, 1, eps, 0], [Some(&x), Some(&l.post_norm), Some(&xn), None, None, None], [1, 1, 1]);
            b.push(K_MLP_GATE_UP, [inter as u32, h as u32, 0, 0], [None, Some(&xn), Some(&act), None, None, Some(&l.gate_up)], matvec_groups(inter as u32));
            b.push(K_MATVEC, [h as u32, inter as u32, 0, 0], [None, Some(&act), Some(&down), None, None, Some(&l.down)], matvec_groups(h as u32));
            b.push(K_ADD, [h as u32, 0, 0, 0], [Some(&x), Some(&down), None, None, None, None], elem(h));
        }
        let body_len = b.ops.len();
        b.push(K_RMS_NORM, [h as u32, 1, eps, 0], [Some(&x), Some(&final_norm), Some(&xn), None, None, None], [1, 1, 1]);
        b.push(K_MATVEC, [vocab as u32, h as u32, 0, 0], [None, Some(&xn), Some(&logits), None, None, Some(lm_head)], matvec_groups(vocab as u32));
        b.push(
            K_ARGMAX_LOCAL,
            [vocab as u32, 0, 0, 0],
            [Some(&logits), Some(&argmax_values), Some(&argmax_indices), None, None, None],
            [argmax_partials as u32, 1, 1],
        );
        b.push(
            K_ARGMAX_FINAL,
            [argmax_partials as u32, 0, 0, 0],
            [Some(&argmax_values), Some(&argmax_indices), Some(&token_id), None, None, None],
            [1, 1, 1],
        );
        let mut ops = b.ops;
        let head = ops.split_off(body_len);

        Ok(Self {
            device,
            queue,
            pipes,
            layout,
            body: ops,
            head,
            dyn_buf,
            dyn_stride,
            k_cache,
            v_cache,
            attn_partials,
            cache_capacity,
            max_ctx,
            kv_dim,
            num_attention_heads: nh,
            head_dim: hd,
            token_id,
            staging,
            pos: 0,
            adapter_name,
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn ensure_capacity(&mut self, required: usize) -> Result<()> {
        if required > self.max_ctx {
            bail!("sequence exceeds the model context limit of {} tokens", self.max_ctx);
        }
        if required <= self.cache_capacity {
            return Ok(());
        }

        let mut capacity = self.cache_capacity;
        while capacity < required {
            capacity = capacity.saturating_mul(2).min(self.max_ctx);
        }

        let new_k: Vec<Buffer> = (0..self.k_cache.len())
            .map(|_| scratch(&self.device, capacity * self.kv_dim, "k_cache"))
            .collect();
        let new_v: Vec<Buffer> = (0..self.v_cache.len())
            .map(|_| scratch(&self.device, capacity * self.kv_dim, "v_cache"))
            .collect();
        let new_partials = scratch(
            &self.device,
            self.num_attention_heads * capacity.div_ceil(ATT_CHUNK as usize) * (self.head_dim + 2),
            "attn_partials",
        );
        let new_dyn = self.device.create_buffer(&BufferDescriptor {
            label: Some("dyn"),
            size: self.dyn_stride * capacity as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if self.pos > 0 {
            let copy_size = self.pos as u64 * self.kv_dim as u64 * 4;
            let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("grow_kv_cache"),
            });
            for ((old, new), (old_v, new_v)) in self
                .k_cache
                .iter()
                .zip(&new_k)
                .zip(self.v_cache.iter().zip(&new_v))
            {
                encoder.copy_buffer_to_buffer(old, 0, new, 0, copy_size);
                encoder.copy_buffer_to_buffer(old_v, 0, new_v, 0, copy_size);
            }
            self.queue.submit(Some(encoder.finish()));
        }

        let mut replacements: Vec<(Buffer, Buffer)> = Vec::with_capacity(
            self.k_cache.len() * 2 + 1,
        );
        replacements.extend(self.k_cache.iter().cloned().zip(new_k.iter().cloned()));
        replacements.extend(self.v_cache.iter().cloned().zip(new_v.iter().cloned()));
        replacements.push((self.attn_partials.clone(), new_partials.clone()));
        for op in self.body.iter_mut().chain(&mut self.head) {
            op.rebind(&self.device, &self.layout, &new_dyn, &replacements);
        }

        self.k_cache = new_k;
        self.v_cache = new_v;
        self.attn_partials = new_partials;
        self.dyn_buf = new_dyn;
        self.cache_capacity = capacity;
        Ok(())
    }

    /// Keeps the first `len` cached positions; later ones are overwritten by
    /// the next tokens.
    pub fn truncate(&mut self, len: usize) {
        self.pos = len.min(self.pos as usize) as u32;
    }

    /// Processes prompt tokens in order with bounded command buffers and a
    /// single logits readback. The transformer body still advances through
    /// the causal sequence token by token, reusing the normal scratch buffers.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        if tokens.is_empty() {
            bail!("cannot prefill an empty prompt");
        }
        let end = (self.pos as usize)
            .checked_add(tokens.len())
            .context("prompt length overflow")?;
        self.ensure_capacity(end)?;

        let start = self.pos;
        let words_per_slot = (self.dyn_stride / 4) as usize;
        let mut dyn_values = vec![0u32; words_per_slot * tokens.len()];
        for (i, &token) in tokens.iter().enumerate() {
            let base = i * words_per_slot;
            dyn_values[base..base + 4].copy_from_slice(&[start + i as u32, token, 0, 0]);
        }
        self.queue.write_buffer(
            &self.dyn_buf,
            start as u64 * self.dyn_stride,
            bytemuck::cast_slice(&dyn_values),
        );

        for (batch_index, batch) in tokens.chunks(PREFILL_BATCH).enumerate() {
            let first = batch_index * PREFILL_BATCH;
            let mut enc = self
                .device
                .create_command_encoder(&CommandEncoderDescriptor { label: Some("prefill") });
            {
                let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("prefill"),
                    timestamp_writes: None,
                });
                for i in 0..batch.len() {
                    let prompt_index = first + i;
                    let pos = start + prompt_index as u32;
                    dispatch_ops(&mut pass, &self.pipes, &self.body, pos, self.dyn_stride);
                    if prompt_index + 1 == tokens.len() {
                        dispatch_ops(&mut pass, &self.pipes, &self.head, pos, self.dyn_stride);
                    }
                }
            }
            if first + batch.len() == tokens.len() {
                enc.copy_buffer_to_buffer(&self.token_id, 0, &self.staging, 0, 4);
            }
            // Submit each bounded batch immediately so encoded command memory
            // does not grow with the complete prompt. Queue ordering preserves
            // the causal order across these submissions.
            self.queue.submit(Some(enc.finish()));
        }
        self.pos = end as u32;
        self.read_token()
    }

    /// Processes one token at the next position. Returns the next token ID if requested.
    pub fn forward(&mut self, token: u32, want_token: bool) -> Result<Option<u32>> {
        self.ensure_capacity(self.pos as usize + 1)?;
        self.queue.write_buffer(
            &self.dyn_buf,
            self.pos as u64 * self.dyn_stride,
            bytemuck::cast_slice(&[self.pos, token, 0, 0]),
        );

        let mut enc = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: Some("forward") });
        {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                label: Some("forward"),
                timestamp_writes: None,
            });
            dispatch_ops(&mut pass, &self.pipes, &self.body, self.pos, self.dyn_stride);
            if want_token {
                dispatch_ops(&mut pass, &self.pipes, &self.head, self.pos, self.dyn_stride);
            }
        }
        if want_token {
            enc.copy_buffer_to_buffer(&self.token_id, 0, &self.staging, 0, 4);
        }
        self.queue.submit(Some(enc.finish()));
        self.pos += 1;

        if !want_token {
            return Ok(None);
        }
        self.read_token().map(Some)
    }

    fn read_token(&self) -> Result<u32> {
        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(PollType::wait_indefinitely())?;
        rx.recv()?.context("mapping token ID buffer")?;
        let token_id = {
            let view = slice.get_mapped_range()?;
            bytemuck::cast_slice::<u8, u32>(&view)[0]
        };
        self.staging.unmap();
        Ok(token_id)
    }
}

fn dispatch_ops(
    pass: &mut wgpu::ComputePass<'_>,
    pipes: &[ComputePipeline],
    ops: &[Op],
    pos: u32,
    dyn_stride: u64,
) {
    let dynamic_offset = (pos as u64 * dyn_stride) as u32;
    let mut current_kernel = None;
    for op in ops {
        if op.kernel == K_ATTENTION_REDUCE && pos + 1 <= ATT_CHUNK {
            continue;
        }
        if current_kernel != Some(op.kernel) {
            pass.set_pipeline(&pipes[op.kernel]);
            current_kernel = Some(op.kernel);
        }
        pass.set_bind_group(0, &op.bind, &[dynamic_offset]);
        let mut groups = op.groups;
        if op.kernel == K_ATTENTION {
            groups[1] = ceil_div(pos + 1, ATT_CHUNK);
        }
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }
}
