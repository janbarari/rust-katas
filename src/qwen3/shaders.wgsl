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
const ATT_WG: u32 = 128u;
const MAX_CTX: u32 = 4096u;

var<workgroup> red: array<f32, 256>;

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
    for (var s = WG / 2u; s > 0u; s = s / 2u) {
        if (lid.x < s) {
            red[lid.x] += red[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        var off = 0u;
        if (P.d == 1u) {
            off = D.pos * P.a;
        }
        S2[off + row] = red[0];
    }
}

// Rotary embedding ("rotate half"). S0 = input [P.a heads, P.b head_dim],
// S1 = output (same shape, written at offset pos * size if P.d == 1),
// S2 = cos/sin table laid out as [MAX_CTX][cos(half), sin(half)].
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

// Causal attention for one query head per workgroup, with grouped KV heads.
// S0 = q [nh, hd], S1 = K cache, S2 = V cache, S3 = score scratch [nh, MAX_CTX],
// S4 = output [nh, hd]. P.a = nh, P.b = nkv, P.c = hd.
var<workgroup> wred: array<f32, 128>;

@compute @workgroup_size(128)
fn k_attention(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wid.x;
    let t = lid.x;
    let hd = P.c;
    let kv_dim = P.b * hd;
    let kvh = h / (P.a / P.b);
    let seq = D.pos + 1u;
    let scale = inverseSqrt(f32(hd));
    let qbase = h * hd;
    let sbase = h * MAX_CTX;

    // Scores and their maximum.
    var lmax = -3.4e38;
    for (var s = t; s < seq; s += ATT_WG) {
        let kb = s * kv_dim + kvh * hd;
        var dotp = 0.0;
        for (var d = 0u; d < hd; d++) {
            dotp += S0[qbase + d] * S1[kb + d];
        }
        let sc = dotp * scale;
        S3[sbase + s] = sc;
        lmax = max(lmax, sc);
    }
    wred[t] = lmax;
    workgroupBarrier();
    for (var st = ATT_WG / 2u; st > 0u; st = st / 2u) {
        if (t < st) {
            wred[t] = max(wred[t], wred[t + st]);
        }
        workgroupBarrier();
    }
    let mx = wred[0];
    workgroupBarrier();

    // exp and sum.
    var lsum = 0.0;
    for (var s = t; s < seq; s += ATT_WG) {
        let e = exp(S3[sbase + s] - mx);
        S3[sbase + s] = e;
        lsum += e;
    }
    wred[t] = lsum;
    workgroupBarrier();
    for (var st = ATT_WG / 2u; st > 0u; st = st / 2u) {
        if (t < st) {
            wred[t] += wred[t + st];
        }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / wred[0];
    workgroupBarrier();

    // Weighted sum of values.
    for (var d = t; d < hd; d += ATT_WG) {
        var acc = 0.0;
        for (var s = 0u; s < seq; s++) {
            acc += S3[sbase + s] * S2[s * kv_dim + kvh * hd + d];
        }
        S4[qbase + d] = acc * inv_sum;
    }
}

// S2 = silu(S0) * S1, elementwise over P.a elements.
@compute @workgroup_size(256)
fn k_silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < P.a) {
        let g = S0[i];
        S2[i] = g / (1.0 + exp(-g)) * S1[i];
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
