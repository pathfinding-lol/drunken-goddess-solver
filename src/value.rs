//! Continuation value W(p_max, f_max, p_alc, f_alc): round win chance at the start of a new turn
//! with a fresh shelf, one free Change, no cards and no active rules.
//!
//! Model
//! -----
//! A new turn deals a shelf from `shelf::base_distribution()`: 1-1-1 (5%), 5-1-1 (45%),
//! 5-5-1 (45%), 5-5-5 (5%). Without cards every glass position is symmetric, so the player
//! effectively gets a uniformly random glass and Femme gets a uniformly random one of the two
//! that remain: each ordered pair of distinct glass indices has probability 1/6.
//!
//! Femme drinks first, then the player; with no rules both bust checks are just
//! `alcohol + ABV >= max`.
//!
//! * `Q_s(p, f)` - value of keeping shelf `s` at `(p, f)`.
//! * `R(p, f) = sum_s prob_s * Q_s(p, f)` - value when no Change is allowed.
//! * `W(p, f) = sum_s prob_s * max(Q_s(p, f), R(p, f))` - the player may keep the shelf or take
//!   the free Change, which deals a fresh shelf that must then be kept.
//!
//! Outcomes inside `Q_s`: Femme busts only -> 1; player busts only -> 0; both bust -> draw rematch
//! (both back to 0, same maxes, next turn has its free Change again, i.e. `d = W(0, 0)`);
//! otherwise the next state `(p + pa, f + fa)`.
//!
//! Because the base shelf only adds alcohol (pa, fa >= 1), the non-draw transitions are acyclic
//! (p and f strictly increase). `d = W(0, 0)` is the only cycle, so the table is computed by
//! backward DP for a fixed `d`, and `d` is found by a scalar fixed-point iteration
//! `d <- W(0, 0)`.

use crate::shelf::{base_distribution, ShelfKey};
use crate::types::ContinuationLookup;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct ContinuationTable {
    pub p_max: i32,
    pub f_max: i32,
    w: Vec<f64>,
}

/// One ordered outcome of a base shelf: (player glass ABV, Femme glass ABV, probability).
struct PairOutcome {
    pa: i32,
    fa: i32,
    prob: f64,
}

struct WeightedShelf {
    prob: f64,
    pairs: Vec<PairOutcome>,
}

/// Aggregate the 6 ordered glass pairs of a shelf by (player ABV, Femme ABV).
fn shelf_pairs(key: ShelfKey) -> Vec<PairOutcome> {
    let vals = [key[0].abv().unwrap_or(1), key[1].abv().unwrap_or(1), key[2].abv().unwrap_or(1)];
    let mut acc: Vec<PairOutcome> = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            if i == j {
                continue;
            }
            let pa = vals[i];
            let fa = vals[j];
            if let Some(slot) = acc.iter_mut().find(|o| o.pa == pa && o.fa == fa) {
                slot.prob += 1.0 / 6.0;
            } else {
                acc.push(PairOutcome { pa, fa, prob: 1.0 / 6.0 });
            }
        }
    }
    acc
}

fn weighted_base_shelves() -> Vec<WeightedShelf> {
    base_distribution()
        .into_iter()
        .map(|(key, prob)| WeightedShelf { prob, pairs: shelf_pairs(key) })
        .collect()
}

/// Hard caps so a bad input cannot allocate an enormous table. Real game maxima are <= 99 for
/// the player and <= 258 for Femme (Challenge round 99).
const P_MAX_CAP: i32 = 256;
const F_MAX_CAP: i32 = 1024;

impl ContinuationTable {
    /// Exact DP for the continuation value table at `(p_max, f_max)`.
    pub fn compute(p_max: i32, f_max: i32) -> Self {
        #[cfg(feature = "speed-profile")]
        let t_compute = std::time::Instant::now();
        let pm = p_max.clamp(0, P_MAX_CAP) as usize;
        let fm = f_max.clamp(0, F_MAX_CAP) as usize;

        if pm == 0 || fm == 0 {
            return Self { p_max, f_max, w: Vec::new() };
        }

        static SHELVES: std::sync::OnceLock<Vec<WeightedShelf>> = std::sync::OnceLock::new();
        let shelves = SHELVES.get_or_init(weighted_base_shelves);
        let mut w = vec![0.0f64; pm * fm];
        let mut qs = [0.0f64; 4];
        debug_assert_eq!(shelves.len(), 4);

        // Scalar fixed point d = W(0, 0) (value of a draw rematch).
        let mut d = 0.0f64;
        for _iter in 0..500 {
            // Backward DP: higher p and higher f are computed first. Every kept shelf adds
            // pa >= 1 and fa >= 1, so W(p + pa, f + fa) is already known in this sweep.
            for p in (0..pm).rev() {
                // Player-bust flags depend only on p and the pair, hoist out of the f loop.
                let s0 = &shelves[0];
                let s1 = &shelves[1];
                let s2 = &shelves[2];
                let s3 = &shelves[3];
                let p0 = s0.prob;
                let p1 = s1.prob;
                let p2 = s2.prob;
                let p3 = s3.prob;
                for f in (0..fm).rev() {
                    let mut q0 = 0.0f64;
                    for pair in &s0.pairs {
                        let np = p + pair.pa as usize;
                        let nf = f + pair.fa as usize;
                        let v = if nf >= fm {
                            if np >= pm { d } else { 1.0 }
                        } else if np >= pm {
                            0.0
                        } else {
                            w[np * fm + nf]
                        };
                        q0 += pair.prob * v;
                    }
                    let mut q1 = 0.0f64;
                    for pair in &s1.pairs {
                        let np = p + pair.pa as usize;
                        let nf = f + pair.fa as usize;
                        let v = if nf >= fm {
                            if np >= pm { d } else { 1.0 }
                        } else if np >= pm {
                            0.0
                        } else {
                            w[np * fm + nf]
                        };
                        q1 += pair.prob * v;
                    }
                    let mut q2 = 0.0f64;
                    for pair in &s2.pairs {
                        let np = p + pair.pa as usize;
                        let nf = f + pair.fa as usize;
                        let v = if nf >= fm {
                            if np >= pm { d } else { 1.0 }
                        } else if np >= pm {
                            0.0
                        } else {
                            w[np * fm + nf]
                        };
                        q2 += pair.prob * v;
                    }
                    let mut q3 = 0.0f64;
                    for pair in &s3.pairs {
                        let np = p + pair.pa as usize;
                        let nf = f + pair.fa as usize;
                        let v = if nf >= fm {
                            if np >= pm { d } else { 1.0 }
                        } else if np >= pm {
                            0.0
                        } else {
                            w[np * fm + nf]
                        };
                        q3 += pair.prob * v;
                    }
                    qs[0] = q0;
                    qs[1] = q1;
                    qs[2] = q2;
                    qs[3] = q3;
                    let r = p0 * q0 + p1 * q1 + p2 * q2 + p3 * q3;
                    // Free Change: keep the shelf or redraw once (value R with no second Change).
                    let wval = p0 * q0.max(r)
                        + p1 * q1.max(r)
                        + p2 * q2.max(r)
                        + p3 * q3.max(r);
                    w[p * fm + f] = wval;
                }
            }

            let nd = w[0]; // W(0, 0)
            if (nd - d).abs() < 1e-14 {
                break;
            }
            d = nd;
        }

        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_table_compute(t_compute.elapsed().as_nanos() as u64);
        Self { p_max, f_max, w }
    }

    /// Round win chance at the start of a new turn (free Change available, no cards, no rules).
    #[inline]
    pub fn get(&self, p_alc: i32, f_alc: i32) -> f64 {
        if self.p_max <= 0 || self.f_max <= 0 || self.w.is_empty() {
            return 0.0;
        }
        let p = p_alc.clamp(0, self.p_max - 1) as usize;
        let f = f_alc.clamp(0, self.f_max - 1) as usize;
        self.w[p * self.f_max as usize + f]
    }
}

/// Process-wide cache of immutable continuation tables. Tables depend only on `(p_max, f_max)`
/// and the fixed base shelf distribution, so every agent/episode on every worker thread shares
/// the same computed tables instead of recomputing them once per episode.
pub struct ContinuationCache;

type TableCell = std::sync::OnceLock<Arc<ContinuationTable>>;

fn global_tables() -> &'static Mutex<HashMap<(i32, i32), Arc<TableCell>>> {
    static TABLES: std::sync::OnceLock<Mutex<HashMap<(i32, i32), Arc<TableCell>>>> =
        std::sync::OnceLock::new();
    TABLES.get_or_init(|| Mutex::new(HashMap::new()))
}

impl Default for ContinuationCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ContinuationCache {
    pub fn new() -> Self {
        Self
    }

    pub fn table(&self, p_max: i32, f_max: i32) -> Arc<ContinuationTable> {
        let key = (p_max, f_max);
        let cell = {
            let mut guard = global_tables().lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                guard
                    .entry(key)
                    .or_insert_with(|| Arc::new(std::sync::OnceLock::new())),
            )
        };
        // Compute once per key process-wide; concurrent callers wait for the first table.
        Arc::clone(cell.get_or_init(|| Arc::new(ContinuationTable::compute(p_max, f_max))))
    }
}

impl ContinuationLookup for ContinuationCache {
    fn w(&self, p_max: i32, f_max: i32, p_alc: i32, f_alc: i32) -> f64 {
        self.table(p_max, f_max).get(p_alc, f_alc)
    }
}
