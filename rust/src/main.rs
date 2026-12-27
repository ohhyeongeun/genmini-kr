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

pub fn matmul_relu(a: &[f64], b: &[f64], bias: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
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
            o_row[j] = (o_row[j] + bias[j]).max(0.0);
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

fn main() {
    let (batch, dim_in, dim_h, steps) = (256, 32, 128, 100);
    let mut rng = Rng::new(42);
    let x: Vec<f64> = (0..batch * dim_in).map(|_| rng.randn()).collect();
    let w1: Vec<f64> = (0..dim_in * dim_h).map(|_| rng.randn() * 0.1).collect();
    let b1 = vec![0.0; dim_h];
    let w2: Vec<f64> = (0..dim_h * dim_in).map(|_| rng.randn() * 0.1).collect();
    let b2 = vec![0.0; dim_in];
    let (_, alpha_bar) = ddpm_linear_schedule(steps, 1e-4, 0.02);

    let t0 = Instant::now();
    let mut cur = x;
    for t in (0..steps).rev() {
        let h = matmul_relu(&cur, &w1, &b1, batch, dim_in, dim_h);
        let eps = matmul_relu(&h, &w2, &b2, batch, dim_h, dim_in);
        let scale = alpha_bar[t].sqrt();
        for i in 0..cur.len() {
            cur[i] = (cur[i] - 0.01 * eps[i]) * scale.max(0.5);
        }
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
}
