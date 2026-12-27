//! Clean-round continuation value W_clean(p_max, f_max, p_alc, f_alc): the exact probability to
//! win the current round from the start of the next turn (fresh shelf, one free Change, no
//! cards, no active rules) while never busting (the player's bust count does not grow).
//!
//! Model
//! -----
//! Same cardless model as `W` in [`crate::value`]: a new turn deals a shelf from
//! `shelf::base_distribution()`; without cards every glass position is symmetric, so the player
//! and Femme each get a uniformly random distinct glass (each ordered pair has probability
//! 1/6). Femme drinks first, then the player; both bust checks are `alcohol + ABV >= max`.
//!
//! * `Q_s(p, f)` - clean-round value of keeping shelf `s` at `(p, f)`.
//! * `R(p, f) = sum_s prob_s * Q_s(p, f)` - value when no Change is allowed.
//! * `W_clean(p, f) = sum_s prob_s * max(Q_s(p, f), R(p, f))` - keep the shelf or take the free
//!   Change (a fresh shelf that must then be kept).
//!
//! Outcomes inside `Q_s`:
//!
//! * Femme busts alone -> 1: the round is won and the player did not bust.
//! * player busts alone -> 0: the player busted, so the clean condition fails.
//! * both bust -> draw rematch: the simulator does not count a double bust as a bust (no life is
//!   lost; the round restarts with both at 0, the same maxes and the free Change), so the value
//!   is `d = W_clean(0, 0)`, the clean analogue of `W`'s draw value `d = W(0, 0)`.
//! * neither busts -> the next state `(p + pa, f + fa)`.
//!
//! The only cycle is the draw rematch, so the table is computed by backward DP for a fixed `d`
//! (p and f strictly increase on every non-draw transition), and `d` is the fixed point
//! `d <- W_clean(0, 0)` found by a scalar iteration from 0.
//!
//! Relation to `W` (measured, not assumed)
//! ---------------------------------------
//! This recurrence is identical to the one in [`crate::value`]: `W` already scores a solo
//! player bust as 0 ("player busts alone: lose") and Femme's solo bust as 1, and the only bust
//! outcome that continues is the double-bust draw ("Draw rematch (no LP loss)", the simulator
//! does not increment `total_busts` on a draw: `vendor/pukey-sim/src/state.rs` `handle_both_bust`).
//! So `W_clean(p, f) == W(p, f)` for every table entry, to machine precision; the tests below
//! and `tests/clean_validate.rs` pin the identity, and the Monte Carlo model rollout in
//! `tests/clean_validate.rs` checks the value against simulated play. Consequence for the
//! leaf: a blend `(1 - alpha) * W + alpha * W_clean` is a no-op in the cardless model. A
//! clean-round signal that differs from `W` must come from a different definition (for example
//! counting the double-bust draw as a bust: set the rematch value to 0) or from the value
//! model / hand-card layer, not from this table.
//!
//! Limits: cardless (no cards in hand, no active tricks, no house-special rules, no shop), so
//! it prices only the no-card continuation; the learned hand-card correction and the value
//! model are not part of it.

use crate::shelf::{base_distribution, ShelfKey};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct CleanTable {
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

/// Hard caps so a bad input cannot allocate an enormous table (same as `ContinuationTable`).
const P_MAX_CAP: i32 = 256;
const F_MAX_CAP: i32 = 1024;

/// One backward sweep of the clean-round DP for a fixed draw-rematch value `d`.
fn sweep(
    shelves: &[WeightedShelf],
    p_max: i32,
    f_max: i32,
    pm: usize,
    fm: usize,
    d: f64,
) -> Vec<f64> {
    let mut w = vec![0.0f64; pm * fm];
    let mut qs = vec![0.0f64; shelves.len()];
    for p in (0..pm).rev() {
        for f in (0..fm).rev() {
            let mut r = 0.0f64;
            for (si, shelf) in shelves.iter().enumerate() {
                let mut q = 0.0f64;
                for pair in &shelf.pairs {
                    let np = p as i32 + pair.pa;
                    let nf = f as i32 + pair.fa;
                    let player_bust = np >= p_max;
                    let fam_bust = nf >= f_max;
                    let v = if fam_bust {
                        if player_bust {
                            d // both bust: draw rematch, no life lost
                        } else {
                            1.0 // Femme busts alone: clean win
                        }
                    } else if player_bust {
                        0.0 // player busts alone: the clean condition fails
                    } else {
                        w[np as usize * fm + nf as usize]
                    };
                    q += pair.prob * v;
                }
                qs[si] = q;
                r += shelf.prob * q;
            }
            let mut wval = 0.0f64;
            for (si, shelf) in shelves.iter().enumerate() {
                wval += shelf.prob * qs[si].max(r);
            }
            w[p * fm + f] = wval;
        }
    }
    w
}

impl CleanTable {
    /// Exact DP for the clean-round continuation table at `(p_max, f_max)`.
    pub fn compute(p_max: i32, f_max: i32) -> Self {
        let pm = p_max.clamp(0, P_MAX_CAP) as usize;
        let fm = f_max.clamp(0, F_MAX_CAP) as usize;
        if pm == 0 || fm == 0 {
            return Self { p_max, f_max, w: Vec::new() };
        }
        let shelves = weighted_base_shelves();
        // Scalar fixed point d = W_clean(0, 0) (value of a draw rematch), from 0 upward.
        let mut d = 0.0f64;
        let mut w = sweep(&shelves, p_max, f_max, pm, fm, d);
        for _iter in 0..500 {
            let nd = w[0];
            if (nd - d).abs() < 1e-14 {
                break;
            }
            d = nd;
            w = sweep(&shelves, p_max, f_max, pm, fm, d);
        }
        Self { p_max, f_max, w }
    }

    /// Clean-round win chance at the start of a new turn (free Change available, no cards, no
    /// rules): P(win the round without the player busting).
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

pub struct CleanCache {
    tables: Mutex<HashMap<(i32, i32), Arc<CleanTable>>>,
}

impl Default for CleanCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CleanCache {
    pub fn new() -> Self {
        Self { tables: Mutex::new(HashMap::new()) }
    }

    pub fn table(&self, p_max: i32, f_max: i32) -> Arc<CleanTable> {
        let mut guard = self.tables.lock().unwrap();
        if let Some(t) = guard.get(&(p_max, f_max)) {
            return Arc::clone(t);
        }
        let t = Arc::new(CleanTable::compute(p_max, f_max));
        guard.insert((p_max, f_max), Arc::clone(&t));
        t
    }

    /// Clean-round value W_clean(p_max, f_max, p_alc, f_alc).
    pub fn w_clean(&self, p_max: i32, f_max: i32, p_alc: i32, f_alc: i32) -> f64 {
        self.table(p_max, f_max).get(p_alc, f_alc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::ContinuationTable;

    #[test]
    fn clean_is_bounded_and_equals_w() {
        for (pm, fm) in [(9, 9), (9, 10), (10, 10), (15, 21)] {
            let clean = CleanTable::compute(pm, fm);
            let w = ContinuationTable::compute(pm, fm);
            for p in 0..pm {
                for f in 0..fm {
                    let c = clean.get(p, f);
                    let v = w.get(p, f);
                    assert!(c.is_finite(), "non-finite W_clean at ({p},{f}) for ({pm},{fm})");
                    assert!((0.0..=1.0).contains(&c), "W_clean out of range at ({p},{f}): {c}");
                    assert!(
                        (c - v).abs() < 1e-12,
                        "W_clean {c} != W {v} at ({p},{f}) for ({pm},{fm})"
                    );
                }
            }
        }
    }

    #[test]
    fn clean_at_zero_is_positive_and_equals_w() {
        for (pm, fm) in [(9, 9), (10, 10)] {
            let clean = CleanTable::compute(pm, fm);
            let w = ContinuationTable::compute(pm, fm);
            let c0 = clean.get(0, 0);
            let w0 = w.get(0, 0);
            assert!(c0 > 0.0, "W_clean(0,0) must be positive for ({pm},{fm}), got {c0}");
            assert!(
                (c0 - w0).abs() < 1e-12,
                "W_clean(0,0) {c0} must equal W(0,0) {w0} for ({pm},{fm})"
            );
        }
    }

    #[test]
    fn clean_is_monotone_in_both_alcohols() {
        let t = CleanTable::compute(15, 21);
        for p in 0..14 {
            for f in 0..21 {
                assert!(
                    t.get(p, f) >= t.get(p + 1, f) - 1e-12,
                    "W_clean should not increase with player alcohol at ({p},{f})"
                );
            }
        }
        for p in 0..15 {
            for f in 0..20 {
                assert!(
                    t.get(p, f) <= t.get(p, f + 1) + 1e-12,
                    "W_clean should not decrease with Femme alcohol at ({p},{f})"
                );
            }
        }
    }

    #[test]
    fn clean_is_a_fixed_point_of_one_sweep() {
        for (pm, fm) in [(9, 9), (10, 12)] {
            let t = CleanTable::compute(pm, fm);
            let d = t.get(0, 0);
            let shelves = weighted_base_shelves();
            let w = sweep(&shelves, pm, fm, pm as usize, fm as usize, d);
            assert!(
                (w[0] - d).abs() < 1e-12,
                "W_clean(0,0) {d} is not a fixed point for ({pm},{fm}): sweep gives {}",
                w[0]
            );
            // One sweep with a slightly higher rematch value must not lower W_clean(0, 0).
            let w_hi = sweep(&shelves, pm, fm, pm as usize, fm as usize, d + 1e-3);
            assert!(w_hi[0] >= w[0] - 1e-15);
            // The value is strictly driven by the rematch value (a draw is reachable).
            assert!(w_hi[0] > w[0], "W_clean(0,0) should depend on the draw value for ({pm},{fm})");
        }
    }

    #[test]
    fn cache_matches_direct_table_and_reuses() {
        let cache = CleanCache::new();
        let t = cache.table(18, 24);
        assert_eq!(cache.w_clean(18, 24, 5, 7), t.get(5, 7));
        assert_eq!(cache.w_clean(18, 24, 0, 0), t.get(0, 0));
        let t2 = cache.table(18, 24);
        assert!(Arc::ptr_eq(&t, &t2));
    }

    #[test]
    fn zero_max_does_not_panic() {
        let t = CleanTable::compute(0, 10);
        assert_eq!(t.get(0, 0), 0.0);
        let t2 = CleanTable::compute(10, 0);
        assert_eq!(t2.get(0, 0), 0.0);
    }
}
