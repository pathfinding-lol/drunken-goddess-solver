//! Compact critic used only by the pick gate (`REFLUX_GATE_CRITIC`, default off).
//!
//! It is a small MLP on the same 398-float observation as pukey's 4-head critic:
//! `398 -> h1 (SiLU) -> h2 (SiLU) -> 2`, where output 0 is the full critic utility without
//! `p_nd` and output 1 is the full critic utility with `p_nd` (see
//! [`crate::campaign::rollout_gate::T1Gate`]). Weights are embedded from
//! `models/gate_critic.gcm` (binary `GCM1`, little-endian f32).

use pukey_sim::OBS_DIM;
use std::sync::OnceLock;

const MAGIC: &[u8; 4] = b"GCM1";
const HEADER_BYTES: usize = 20;

/// Compact gate-critic MLP. The activation vectors live in the struct so a per-episode
/// `T1Gate` can call [`GateCritic::utility`] without allocating.
#[derive(Clone, Debug)]
pub struct GateCritic {
    in_dim: usize,
    h1: usize,
    h2: usize,
    out_dim: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
    act1: Vec<f32>,
    act2: Vec<f32>,
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let s: [u8; 4] = bytes
        .get(off..off + 4)
        .ok_or_else(|| "gate critic model truncated".to_string())?
        .try_into()
        .map_err(|_| "gate critic model truncated".to_string())?;
    Ok(u32::from_le_bytes(s))
}

fn read_vec_f32(bytes: &[u8], off: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let need = n
        .checked_mul(4)
        .ok_or_else(|| "gate critic model size overflow".to_string())?;
    let raw = bytes
        .get(*off..*off + need)
        .ok_or_else(|| "gate critic model truncated".to_string())?;
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    *off += need;
    Ok(out)
}

impl GateCritic {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_BYTES || &bytes[..4] != MAGIC {
            return Err("gate critic model: bad magic".to_string());
        }
        let in_dim = read_u32(bytes, 4)? as usize;
        let h1 = read_u32(bytes, 8)? as usize;
        let h2 = read_u32(bytes, 12)? as usize;
        let out_dim = read_u32(bytes, 16)? as usize;
        if in_dim != OBS_DIM {
            return Err(format!(
                "gate critic model: in_dim {in_dim} != OBS_DIM {OBS_DIM}"
            ));
        }
        if out_dim < 2 || h1 == 0 || h2 == 0 {
            return Err("gate critic model: bad dimensions".to_string());
        }
        let mut off = HEADER_BYTES;
        let w1 = read_vec_f32(bytes, &mut off, h1 * in_dim)?;
        let b1 = read_vec_f32(bytes, &mut off, h1)?;
        let w2 = read_vec_f32(bytes, &mut off, h2 * h1)?;
        let b2 = read_vec_f32(bytes, &mut off, h2)?;
        let w3 = read_vec_f32(bytes, &mut off, out_dim * h2)?;
        let b3 = read_vec_f32(bytes, &mut off, out_dim)?;
        if off != bytes.len() {
            return Err(format!(
                "gate critic model: trailing bytes {} != {}",
                off,
                bytes.len()
            ));
        }
        Ok(Self {
            in_dim,
            h1,
            h2,
            out_dim,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            act1: vec![0.0; h1],
            act2: vec![0.0; h2],
        })
    }

    /// Embedded trained model (`models/gate_critic.gcm`).
    pub fn load_default() -> Result<Self, String> {
        static EMBEDDED: OnceLock<Result<GateCritic, String>> = OnceLock::new();
        EMBEDDED
            .get_or_init(|| Self::from_bytes(include_bytes!("../../models/gate_critic.gcm")))
            .clone()
    }

    pub fn param_count(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len() + self.w3.len() + self.b3.len()
    }

    /// Full-critic utility estimate: `p_nd=true` includes the `6 * p_nd` term, `false` does not.
    pub fn utility(&mut self, obs: &[f32; OBS_DIM], p_nd: bool) -> f32 {
        let x = &obs[..self.in_dim];
        for j in 0..self.h1 {
            let row = &self.w1[j * self.in_dim..(j + 1) * self.in_dim];
            let mut s = self.b1[j];
            for i in 0..self.in_dim {
                s += row[i] * x[i];
            }
            self.act1[j] = s / (1.0 + (-s).exp());
        }
        for j in 0..self.h2 {
            let row = &self.w2[j * self.h1..(j + 1) * self.h1];
            let mut s = self.b2[j];
            for i in 0..self.h1 {
                s += row[i] * self.act1[i];
            }
            self.act2[j] = s / (1.0 + (-s).exp());
        }
        let o = if p_nd && self.out_dim > 1 { 1 } else { 0 };
        let row = &self.w3[o * self.h2..(o + 1) * self.h2];
        let mut s = self.b3[o];
        for i in 0..self.h2 {
            s += row[i] * self.act2[i];
        }
        s
    }
}

/// Full-size gate critic (`REFLUX_GATE_CRITIC=2`), used only by `T1Gate::compare_slots`.
///
/// Input is the 398-float root observation, rearranged for the candidate slot (global 182,
/// selected slot 24, other two slots 48, offers 144), plus a 3-float one-hot candidate slot
/// (`401 = 398 + 3`). The trunk has hidden width 256 and four hidden layers
/// (`401 -> 256 -> 256 -> 256 -> 256 -> 1`), matching the full critic's hidden width
/// (`hidden_dim = 256`) and a deeper stack than the compact gate critic. Two scores per
/// compare give the predicted utility margin (slot A minus slot B). Loaded once at runtime
/// from `REFLUX_FULL_GATE_MODEL` (default `models/full_gate_critic.fgc`, magic `FGC1`).
#[derive(Clone, Debug)]
pub struct FullGateCritic {
    dims: Vec<usize>,
    weights: Vec<Vec<f32>>,
    biases: Vec<Vec<f32>>,
}

const FULL_GATE_IN: usize = OBS_DIM + 3;
const FGC_HEADER_BYTES: usize = 8;

impl FullGateCritic {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < FGC_HEADER_BYTES || &bytes[..4] != b"FGC1" {
            return Err("full gate critic: bad magic".to_string());
        }
        let n_layers = read_u32(bytes, 4)? as usize;
        if n_layers < 2 || n_layers > 8 {
            return Err("full gate critic: bad layer count".to_string());
        }
        let dims_off = FGC_HEADER_BYTES;
        let mut off = dims_off + (n_layers + 1) * 4;
        if bytes.len() < off {
            return Err("full gate critic: truncated header".to_string());
        }
        let mut dims = Vec::with_capacity(n_layers + 1);
        for i in 0..=n_layers {
            dims.push(read_u32(bytes, dims_off + i * 4)? as usize);
        }
        if dims[0] != FULL_GATE_IN {
            return Err(format!("full gate critic: in_dim {} != {FULL_GATE_IN}", dims[0]));
        }
        if *dims.last().unwrap() != 1 {
            return Err("full gate critic: out_dim must be 1".to_string());
        }
        if dims.iter().skip(1).take(n_layers - 1).any(|&d| d > 512) {
            return Err("full gate critic: hidden width > 512".to_string());
        }
        let mut weights = Vec::with_capacity(n_layers);
        let mut biases = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let n_in = dims[i];
            let n_out = dims[i + 1];
            weights.push(read_vec_f32(bytes, &mut off, n_out * n_in)?);
            biases.push(read_vec_f32(bytes, &mut off, n_out)?);
        }
        if off != bytes.len() {
            return Err(format!("full gate critic: trailing bytes {} != {}", off, bytes.len()));
        }
        Ok(Self {
            dims,
            weights,
            biases,
        })
    }

    /// Load the model named by `REFLUX_FULL_GATE_MODEL` (default `models/full_gate_critic.fgc`).
    pub fn load_default() -> Result<Self, String> {
        static FULL: OnceLock<Result<FullGateCritic, String>> = OnceLock::new();
        FULL.get_or_init(|| {
            let path = std::env::var("REFLUX_FULL_GATE_MODEL")
                .unwrap_or_else(|_| "models/full_gate_critic.fgc".to_string());
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("full gate critic: read {path}: {e}"))?;
            Self::from_bytes(&bytes)
        })
        .clone()
    }

    pub fn param_count(&self) -> usize {
        self.weights.iter().map(|w| w.len()).sum::<usize>()
            + self.biases.iter().map(|b| b.len()).sum::<usize>()
    }

    #[inline]
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn forward_layer(&self, l: usize, input: &[f32], out: &mut [f32], activate: bool) {
        let n_in = self.dims[l];
        let n_out = self.dims[l + 1];
        let w = &self.weights[l];
        let b = &self.biases[l];
        for j in 0..n_out {
            let row = &w[j * n_in..(j + 1) * n_in];
            let mut s = b[j];
            for i in 0..n_in {
                s += row[i] * input[i];
            }
            out[j] = if activate { Self::silu(s) } else { s };
        }
    }

    /// Predicted critic utility of `obs` with candidate pick slot `slot` (0..2) selected.
    pub fn score(&mut self, obs: &[f32; OBS_DIM], slot: u8) -> f32 {
        let mut x = [0.0f32; FULL_GATE_IN];
        let s = slot.min(2) as usize;
        x[..182].copy_from_slice(&obs[..182]);
        x[182..206].copy_from_slice(&obs[182 + 24 * s..182 + 24 * (s + 1)]);
        let o0 = (s + 1) % 3;
        let o1 = (s + 2) % 3;
        x[206..230].copy_from_slice(&obs[182 + 24 * o0..182 + 24 * (o0 + 1)]);
        x[230..254].copy_from_slice(&obs[182 + 24 * o1..182 + 24 * (o1 + 1)]);
        x[254..398].copy_from_slice(&obs[254..398]);
        x[OBS_DIM + s] = 1.0;
        let n_layers = self.dims.len() - 1;
        let mut cur = [0.0f32; 512];
        let mut nxt = [0.0f32; 512];
        self.forward_layer(0, &x, &mut cur[..self.dims[1]], true);
        for l in 1..n_layers - 1 {
            let n_in = self.dims[l];
            let n_out = self.dims[l + 1];
            self.forward_layer(l, &cur[..n_in], &mut nxt[..n_out], true);
            std::mem::swap(&mut cur, &mut nxt);
        }
        let n_in = self.dims[n_layers - 1];
        let w = &self.weights[n_layers - 1];
        let b = &self.biases[n_layers - 1];
        let mut out = b[0];
        for i in 0..n_in {
            out += w[i] * cur[i];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_loads_and_is_small() {
        let model = GateCritic::load_default().expect("embedded gate critic");
        // Full critic has 782,733 parameters; the compact gate critic must stay under 10%.
        assert!(
            model.param_count() * 10 < 782_733,
            "gate critic has {} params",
            model.param_count()
        );
        let mut m = model;
        let obs = [0.0f32; OBS_DIM];
        assert!(m.utility(&obs, false).is_finite());
        assert!(m.utility(&obs, true).is_finite());
    }
}
