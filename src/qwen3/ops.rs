//! Numeric kernels. Matrices are row-major f32 in PyTorch layout [out, in].

use rayon::prelude::*;

/// out = W x, where W is [rows, cols] row-major.
pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        *o = dot(&w[r * cols..(r + 1) * cols], x);
    });
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// RMSNorm in place: x * rsqrt(mean(x^2) + eps) * weight.
pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * inv * w;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Rotary position embedding, "rotate half" convention used by Qwen.
/// `x` holds `n_heads` consecutive vectors of length `head_dim`.
pub fn apply_rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for head in x.chunks_exact_mut(head_dim).take(n_heads) {
        for i in 0..half {
            let freq = (theta as f64).powf(-(2.0 * i as f64) / head_dim as f64);
            let (sin, cos) = (pos as f64 * freq).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = b * cos + a * sin;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn matvec_small() {
        // [[1,2],[3,4]] * [5,6] = [17,39]
        let w = [1.0, 2.0, 3.0, 4.0];
        let mut out = [0.0; 2];
        matvec(&w, 2, 2, &[5.0, 6.0], &mut out);
        assert_eq!(out, [17.0, 39.0]);
    }

    #[test]
    fn rms_norm_unit_weight() {
        // mean(x^2) = 12.5 for [3, 4]
        let mut x = [3.0, 4.0];
        rms_norm(&mut x, &[1.0, 1.0], 0.0);
        assert!(approx(x[0], 3.0 / 12.5f32.sqrt()));
        assert!(approx(x[1], 4.0 / 12.5f32.sqrt()));
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0, 2.0, 3.0];
        softmax(&mut x);
        assert!(approx(x.iter().sum::<f32>(), 1.0));
        assert!(x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        let orig = x;
        apply_rope(&mut x, 1, 4, 0, 1_000_000.0);
        assert_eq!(x, orig);
    }

    #[test]
    fn rope_preserves_norm() {
        let mut x = [1.0, -2.0, 0.5, 3.0, 0.1, 0.2, -0.3, 0.4];
        let before: f32 = x.iter().map(|v| v * v).sum();
        apply_rope(&mut x, 2, 4, 7, 10_000.0);
        let after: f32 = x.iter().map(|v| v * v).sum();
        assert!(approx(before, after));
    }
}
