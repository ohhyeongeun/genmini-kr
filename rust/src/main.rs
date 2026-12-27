//! Zero-dependency high-speed Rust dense layer + DDPM diffusion schedule & reverse sampler for `genmini-kr`.

use std::time::Instant;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed | 1) }
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        (x as f64) / (u64::MAX as f64)
    }
    pub fn randn(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

pub fn matmul_linear(a: &[f64], b: &[f64], bias: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let a_ip = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let o_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                o_row[j] += a_ip * b_row[j];
            }
        }
        let o_row = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            o_row[j] += bias[j];
        }
    }
    out
}

pub fn matmul_relu(a: &[f64], b: &[f64], bias: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = matmul_linear(a, b, bias, m, k, n);
    for v in &mut out {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    out
}

pub fn ddpm_linear_schedule(steps: usize, beta_start: f64, beta_end: f64) -> (Vec<f64>, Vec<f64>) {
    let mut betas = Vec::with_capacity(steps);
    let mut alpha_bar = Vec::with_capacity(steps);
    let mut prod = 1.0;
    for t in 0..steps {
        let b = beta_start + (beta_end - beta_start) * (t as f64 / (steps - 1).max(1) as f64);
        betas.push(b);
        prod *= 1.0 - b;
        alpha_bar.push(prod);
    }
    (betas, alpha_bar)
}

/// DDPM posterior reverse transition matching Python `Diffusion.sample` in `src/genmini/models.py`.
pub fn ddpm_reverse_step(
    cur: &mut [f64],
    eps: &[f64],
    beta: f64,
    alpha_bar_t: f64,
    alpha_bar_prev: f64,
    t: usize,
    rng: &mut Rng,
) {
    let sqrt_one_minus_bar = (1.0 - alpha_bar_t).sqrt();
    let sqrt_bar = alpha_bar_t.sqrt().max(1e-12);
    let one_minus_bar = (1.0 - alpha_bar_t).max(1e-12);
    let coef_clean = alpha_bar_prev.sqrt() * beta / one_minus_bar;
    let coef_x = (1.0 - beta).sqrt() * (1.0 - alpha_bar_prev) / one_minus_bar;
    let post_std = if t > 0 {
        (beta * (1.0 - alpha_bar_prev) / one_minus_bar).sqrt()
    } else {
        0.0
    };
    for i in 0..cur.len() {
        let clean = ((cur[i] - sqrt_one_minus_bar * eps[i]) / sqrt_bar).clamp(-1.0, 1.0);
        let mean = coef_clean * clean + coef_x * cur[i];
        cur[i] = if t > 0 {
            mean + post_std * rng.randn()
        } else {
            mean
        };
    }
}

fn main() {
    let (batch, dim_in, dim_h, steps) = (256, 32, 128, 100);
    let mut rng = Rng::new(42);
    let x: Vec<f64> = (0..batch * dim_in).map(|_| rng.randn()).collect();
    let w1: Vec<f64> = (0..dim_in * dim_h).map(|_| rng.randn() * 0.1).collect();
    let b1 = vec![0.0; dim_h];
    let w2: Vec<f64> = (0..dim_h * dim_in).map(|_| rng.randn() * 0.1).collect();
    let b2 = vec![0.0; dim_in];
    let (betas, alpha_bar) = ddpm_linear_schedule(steps, 1e-4, 0.02);

    let t0 = Instant::now();
    let mut cur = x;
    for t in (0..steps).rev() {
        let h = matmul_relu(&cur, &w1, &b1, batch, dim_in, dim_h);
        let eps = matmul_linear(&h, &w2, &b2, batch, dim_h, dim_in);
        let alpha_bar_prev = if t > 0 { alpha_bar[t - 1] } else { 1.0 };
        ddpm_reverse_step(
            &mut cur,
            &eps,
            betas[t],
            alpha_bar[t],
            alpha_bar_prev,
            t,
            &mut rng,
        );
    }
    let dt = t0.elapsed().as_secs_f64();
    let mean: f64 = cur.iter().sum::<f64>() / cur.len() as f64;
    println!(
        "genmini-rs: {steps}-step DDPM reverse pass (batch={batch}, {dim_in}->{dim_h}->{dim_in}) in {dt:.4}s ({:.0} steps/s) | mean={mean:.6}",
        steps as f64 / dt.max(1e-6)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schedule_monotonic_decreasing() {
        let (_, ab) = ddpm_linear_schedule(50, 1e-4, 0.02);
        assert_eq!(ab.len(), 50);
        for w in ab.windows(2) {
            assert!(w[1] < w[0] && w[1] > 0.0);
        }
    }

    #[test]
    fn test_matmul_linear_preserves_negative_noise() {
        let a = vec![1.0, -2.0];
        let b = vec![-1.5, 0.5, 0.5, -1.0];
        let bias = vec![-0.25, 0.25];
        let lin = matmul_linear(&a, &b, &bias, 1, 2, 2);
        let relu = matmul_relu(&a, &b, &bias, 1, 2, 2);
        assert!((lin[0] - (-2.75)).abs() < 1e-12);
        assert!((lin[1] - 2.75).abs() < 1e-12);
        assert_eq!(relu[0], 0.0);
        assert!((relu[1] - 2.75).abs() < 1e-12);
    }

    #[test]
    fn test_ddpm_reverse_step_matches_python_formula() {
        let mut rng = Rng::new(7);
        // t = 0: alpha_bar_prev = 1.0, no posterior noise added.
        let beta = 0.02;
        let bar = 0.85;
        let prev = 1.0;
        let mut cur = vec![0.4, -0.8];
        let eps = vec![-0.5, 1.2];
        let expected: Vec<f64> = cur
            .iter()
            .zip(eps.iter())
            .map(|(&x, &e)| {
                let clean = ((x - (1.0 - bar).sqrt() * e) / bar.sqrt()).clamp(-1.0, 1.0);
                (prev.sqrt() * beta * clean + (1.0 - beta).sqrt() * (1.0 - prev) * x) / (1.0 - bar)
            })
            .collect();
        ddpm_reverse_step(&mut cur, &eps, beta, bar, prev, 0, &mut rng);
        for (a, b) in cur.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // t > 0: posterior noise is added using sqrt(beta * (1 - prev) / (1 - bar)).
        let prev_t = 0.9;
        let mut cur_t = vec![0.4];
        let eps_t = vec![-0.5];
        let mut rng_ref = Rng::new(99);
        let mut rng_step = Rng::new(99);
        let z = rng_ref.randn();
        let clean = ((0.4_f64 - (1.0 - bar).sqrt() * (-0.5)) / bar.sqrt()).clamp(-1.0, 1.0);
        let mean = (prev_t.sqrt() * beta * clean + (1.0 - beta).sqrt() * (1.0 - prev_t) * 0.4)
            / (1.0 - bar);
        let expected_t = mean + (beta * (1.0 - prev_t) / (1.0 - bar)).sqrt() * z;
        ddpm_reverse_step(&mut cur_t, &eps_t, beta, bar, prev_t, 5, &mut rng_step);
        assert!((cur_t[0] - expected_t).abs() < 1e-12);
    }
}
