// Qwen3 compute kernels. Every entry point shares one bind group layout:
//   @binding(0) P   per-op constants (meaning depends on the kernel)
//   @binding(1) D   per-token dynamic values: pos, token
//   @binding(2..6) S0..S4 f32 storage buffers (roles documented per kernel)
//   @binding(7)    W  packed bf16 weights (read-only)

struct Params {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

struct Dyn {
    pos: u32,
    token: u32,
    p2: u32,
    p3: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> D: Dyn;
@group(0) @binding(2) var<storage, read_write> S0: array<f32>;
@group(0) @binding(3) var<storage, read_write> S1: array<f32>;
@group(0) @binding(4) var<storage, read_write> S2: array<f32>;
@group(0) @binding(5) var<storage, read_write> S3: array<f32>;
@group(0) @binding(6) var<storage, read_write> S4: array<f32>;
// Packed bf16 weights: two values per u32, element 2k in the low half.
@group(0) @binding(7) var<storage, read> W: array<u32>;

// bf16 -> f32 is a shift into the high half of the f32 bit pattern.
fn bf16_lo(w: u32) -> f32 {
    return bitcast<f32>(w << 16u);
}

fn bf16_hi(w: u32) -> f32 {
    return bitcast<f32>(w & 0xffff0000u);
}

const WG: u32 = 256u;
// Reduce each workgroup's 256 accumulators in two synchronized stages.
const REDUCE_PARTIALS: u32 = 16u;
const REDUCE_STRIDE: u32 = WG / REDUCE_PARTIALS;
const ATT_WG: u32 = 128u;
const ATT_CHUNK: u32 = 128u;

var<workgroup> red: array<f32, 256>;
var<workgroup> red_idx: array<u32, 256>;
var<workgroup> red_up: array<f32, 256>;
var<workgroup> red_part: array<f32, 16>;
var<workgroup> red_up_part: array<f32, 16>;

fn as_f32(v: u32) -> f32 {
    return bitcast<f32>(v);
}

// Token embedding lookup.
// W = embedding table [vocab, dim] (bf16), S1 = output [dim]. P.a = dim.
@compute @workgroup_size(256)
fn k_embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < P.a) {
        let e = D.token * P.a + i;
        let w = W[e >> 1u];
        S1[i] = select(bf16_lo(w), bf16_hi(w), (e & 1u) == 1u);
    }
}

// RMSNorm over `P.b` contiguous groups of length `P.a`, one workgroup per group.
// S0 = input, S1 = weight [P.a], S2 = output. P.c = eps as f32 bits.
@compute @workgroup_size(256)
fn k_rms_norm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dim = P.a;
    let base = wid.x * dim;
    var acc = 0.0;
    for (var i = lid.x; i < dim; i += WG) {
        let v = S0[base + i];
        acc += v * v;
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s = s / 2u) {
        if (lid.x < s) {
            red[lid.x] += red[lid.x + s];
        }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(dim) + as_f32(P.c));
    for (var i = lid.x; i < dim; i += WG) {
        S2[base + i] = S0[base + i] * inv * S1[i];
    }
}

// y = W x. One workgroup per output row. Reads two weights per iteration.
// W = [P.a rows, P.b cols] (bf16, P.b must be even), S1 = x [P.b], S2 = y.
// If P.d == 1, y is written at offset pos * rows (used to fill the KV cache).
@compute @workgroup_size(256)
fn k_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x + wid.y * nwg.x;
    if (row >= P.a) {
        return;
    }
    let pairs = P.b / 2u;
    let wbase = row * pairs;
    var acc = 0.0;
    for (var c = lid.x; c < pairs; c += WG) {
        let w = W[wbase + c];
        acc += bf16_lo(w) * S1[2u * c] + bf16_hi(w) * S1[2u * c + 1u];
    }
    red[lid.x] = acc;
    workgroupBarrier();
    if (lid.x < REDUCE_PARTIALS) {
        var partial = 0.0;
        for (var i = 0u; i < REDUCE_STRIDE; i += 1u) {
            partial += red[i * REDUCE_PARTIALS + lid.x];
        }
        red_part[lid.x] = partial;
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        var sum = 0.0;
        for (var i = 0u; i < REDUCE_PARTIALS; i += 1u) {
            sum += red_part[i];
        }
        var off = 0u;
        if (P.d == 1u) {
            off = D.pos * P.a;
        }
        S2[off + row] = sum;
    }
}

// Rotary embedding ("rotate half"). S0 = input [P.a heads, P.b head_dim],
// S1 = output (same shape, written at offset pos * size if P.d == 1),
// S2 = cos/sin table laid out as [model context][cos(half), sin(half)].
@compute @workgroup_size(256)
fn k_rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hd = P.b;
    let hf = hd / 2u;
    let idx = gid.x;
    if (idx >= P.a * hf) {
        return;
    }
    let h = idx / hf;
    let i = idx % hf;
    let tbl = D.pos * 2u * hf;
    let c = S2[tbl + i];
    let s = S2[tbl + hf + i];
    let base = h * hd;
    let a = S0[base + i];
    let b = S0[base + i + hf];
    var off = 0u;
    if (P.d == 1u) {
        off = D.pos * P.a * hd;
    }
    S1[off + base + i] = a * c - b * s;
    S1[off + base + i + hf] = b * c + a * s;
}

// Causal attention partial for one query head and context chunk per workgroup.
// S3 stores [max, sum, weighted V...] for every (head, chunk).
// S0 = q [nh, hd], S1 = K cache, S2 = V cache. P.a = nh, P.b = nkv, P.c = hd.
var<workgroup> wred: array<f32, 128>;
var<workgroup> att_scores: array<f32, 128>;

@compute @workgroup_size(128)
fn k_attention(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    let chunk = wid.y;
    let t = lid.x;
    let hd = P.c;
    let kv_dim = P.b * hd;
    let kvh = h / (P.a / P.b);
    let seq = D.pos + 1u;
    let start = chunk * ATT_CHUNK;
    if (start >= seq) {
        return;
    }
    let end = min(start + ATT_CHUNK, seq);
    let scale = inverseSqrt(f32(hd));
    let qbase = h * hd;

    // Score this chunk and find its local maximum.
    var lmax = -3.4e38;
    let s = start + t;
    if (s < end) {
        let kb = s * kv_dim + kvh * hd;
        // Keep four independent accumulation chains so the key score does
        // not depend on one serial add for every head dimension.
        var dotp4 = vec4<f32>(0.0);
        var d = 0u;
        for (; d + 4u <= hd; d += 4u) {
            dotp4.x += S0[qbase + d] * S1[kb + d];
            dotp4.y += S0[qbase + d + 1u] * S1[kb + d + 1u];
            dotp4.z += S0[qbase + d + 2u] * S1[kb + d + 2u];
            dotp4.w += S0[qbase + d + 3u] * S1[kb + d + 3u];
        }
        var dotp = dotp4.x + dotp4.y + dotp4.z + dotp4.w;
        for (; d < hd; d += 1u) {
            dotp += S0[qbase + d] * S1[kb + d];
        }
        lmax = dotp * scale;
        att_scores[t] = lmax;
    } else {
        att_scores[t] = -3.4e38;
    }
    wred[t] = lmax;
    workgroupBarrier();
    for (var st = ATT_CHUNK / 2u; st > 0u; st = st / 2u) {
        if (t < st) {
            wred[t] = max(wred[t], wred[t + st]);
        }
        workgroupBarrier();
    }
    let mx = wred[0];
    workgroupBarrier();

    // Normalize within this chunk and compute its softmax denominator.
    let e = exp(att_scores[t] - mx);
    att_scores[t] = e;
    wred[t] = e;
    workgroupBarrier();
    for (var st = ATT_CHUNK / 2u; st > 0u; st = st / 2u) {
        if (t < st) {
            wred[t] += wred[t + st];
        }
        workgroupBarrier();
    }
    let chunk_sum = wred[0];
    workgroupBarrier();

    // Store unnormalized weighted values. A second kernel merges these
    // partials using the chunk maxima and sums above.
    let partials_per_head = nwg.y * (hd + 2u);
    let base = h * partials_per_head + chunk * (hd + 2u);
    if (t == 0u) {
        if (nwg.y > 1u) {
            S3[base] = mx;
            S3[base + 1u] = chunk_sum;
        }
    }
    for (var d = t; d < hd; d += ATT_WG) {
        var acc = 0.0;
        for (var i = 0u; i < end - start; i++) {
            let pos = start + i;
            acc += att_scores[i] * S2[pos * kv_dim + kvh * hd + d];
        }
        if (nwg.y == 1u) {
            S4[h * hd + d] = acc / chunk_sum;
        } else {
            S3[base + 2u + d] = acc;
        }
    }
}

// Merge chunk softmax statistics and weighted values for one query head.
// S3 = [max, sum, weighted V...] per chunk, S4 = output [nh, hd].
@compute @workgroup_size(128)
fn k_attention_reduce(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    let t = lid.x;
    let hd = P.c;
    let splits = (D.pos + ATT_CHUNK) / ATT_CHUNK;
    let stride = splits * (hd + 2u);
    let base = h * stride;

    var local_max = -3.4e38;
    // A lane may own multiple chunks when the context exceeds ATT_WG chunks.
    for (var i = t; i < splits; i += ATT_WG) {
        local_max = max(local_max, S3[base + i * (hd + 2u)]);
    }
    wred[t] = local_max;
    workgroupBarrier();
    for (var st = ATT_WG / 2u; st > 0u; st = st / 2u) {
        if (t < st) {
            wred[t] = max(wred[t], wred[t + st]);
        }
        workgroupBarrier();
    }
    let mx = wred[0];
    workgroupBarrier();

    var denom_part = 0.0;
    for (var i = t; i < splits; i += ATT_WG) {
        let chunk_base = base + i * (hd + 2u);
        denom_part += exp(S3[chunk_base] - mx) * S3[chunk_base + 1u];
    }
    wred[t] = denom_part;
    workgroupBarrier();
    for (var st = ATT_WG / 2u; st > 0u; st = st / 2u) {
        if (t < st) {
            wred[t] += wred[t + st];
        }
        workgroupBarrier();
    }
    let denom = wred[0];
    workgroupBarrier();

    for (var d = t; d < hd; d += ATT_WG) {
        var value = 0.0;
        for (var i = 0u; i < splits; i++) {
            let chunk_base = base + i * (hd + 2u);
            let scale = exp(S3[chunk_base] - mx);
            value += scale * S3[chunk_base + 2u + d];
        }
        S4[h * hd + d] = value / denom;
    }
}

// First argmax stage: each workgroup reduces WG logits. S0 = logits [P.a],
// S1 = partial maxima, S2 = corresponding indices encoded as u32.
@compute @workgroup_size(256)
fn k_argmax_local(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    var best = -3.4e38;
    var best_idx = 0u;
    let i = wid.x * WG + lane;
    if (i < P.a) {
        let value = S0[i];
        if (value > best || (value == best && i > best_idx)) {
            best = value;
            best_idx = i;
        }
    }
    red[lane] = best;
    red_idx[lane] = best_idx;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            let other = red[lane + stride];
            let other_idx = red_idx[lane + stride];
            if (other > red[lane] || (other == red[lane] && other_idx > red_idx[lane])) {
                red[lane] = other;
                red_idx[lane] = other_idx;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        S1[wid.x] = red[0];
        S2[wid.x] = bitcast<f32>(red_idx[0]);
    }
}

// Final argmax stage over the small set of partial winners. S0 = partial
// maxima, S1 = corresponding indices encoded as u32, S2[0] = token ID.
@compute @workgroup_size(256)
fn k_argmax_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    var best = -3.4e38;
    var best_idx = 0u;
    for (var i = lane; i < P.a; i += WG) {
        let value = S0[i];
        let index = bitcast<u32>(S1[i]);
        if (value > best || (value == best && index > best_idx)) {
            best = value;
            best_idx = index;
        }
    }
    red[lane] = best;
    red_idx[lane] = best_idx;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            let other = red[lane + stride];
            let other_idx = red_idx[lane + stride];
            if (other > red[lane] || (other == red[lane] && other_idx > red_idx[lane])) {
                red[lane] = other;
                red_idx[lane] = other_idx;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        S2[0] = bitcast<f32>(red_idx[0]);
    }
}

// Fused SwiGLU input projection. W contains [gate; up], each [P.a, P.b].
// S1 = input [P.b], S2 = silu(gate) * up (one value per output row).
// Each workgroup computes the gate and up dot products for one row.
@compute @workgroup_size(256)
fn k_mlp_gate_up(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x + wid.y * nwg.x;
    if (row >= P.a) {
        return;
    }
    let pairs = P.b / 2u;
    let gate_base = row * pairs;
    let up_base = (P.a + row) * pairs;
    var gate_acc = 0.0;
    var up_acc = 0.0;
    for (var c = lid.x; c < pairs; c += WG) {
        let gate_w = W[gate_base + c];
        let up_w = W[up_base + c];
        let x0 = S1[2u * c];
        let x1 = S1[2u * c + 1u];
        gate_acc += bf16_lo(gate_w) * x0 + bf16_hi(gate_w) * x1;
        up_acc += bf16_lo(up_w) * x0 + bf16_hi(up_w) * x1;
    }
    red[lid.x] = gate_acc;
    red_up[lid.x] = up_acc;
    workgroupBarrier();
    if (lid.x < REDUCE_PARTIALS) {
        var gate_partial = 0.0;
        var up_partial = 0.0;
        for (var i = 0u; i < REDUCE_STRIDE; i += 1u) {
            let idx = i * REDUCE_PARTIALS + lid.x;
            gate_partial += red[idx];
            up_partial += red_up[idx];
        }
        red_part[lid.x] = gate_partial;
        red_up_part[lid.x] = up_partial;
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        var gate = 0.0;
        var up = 0.0;
        for (var i = 0u; i < REDUCE_PARTIALS; i += 1u) {
            gate += red_part[i];
            up += red_up_part[i];
        }
        S2[row] = gate / (1.0 + exp(-gate)) * up;
    }
}

// S0 += S1, elementwise over P.a elements.
@compute @workgroup_size(256)
fn k_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < P.a) {
        S0[i] += S1[i];
    }
}
