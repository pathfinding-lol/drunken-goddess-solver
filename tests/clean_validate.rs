//! Validation of the exact clean-round table `W_clean` (idea Z3, `docs/IDEAS_PUKEY_STRATEGY_V3.md`).
//!
//! `W` (and `W_clean`) are cardless model values: a no-card next-turn state with uniformly
//! random glass picks does not exist as a playable `pukey_sim` state (Femme's and the player's
//! choices are policy-driven in the simulator), and `W` itself has no simulator test. So the
//! check here is an independent Monte Carlo policy evaluation of the model:
//!
//! * `clean_table_matches_model_rollout`: simulate the clean-round model with a deterministic
//!   RNG, using the DP-optimal keep/change policy from the table, and compare the empirical
//!   clean-win rate from (0, 0) with `W_clean(0, 0)` for two table shapes. A wrong DP
//!   recurrence or a wrong draw fixed point breaks this.
//! * `clean_equals_w_everywhere`: on a larger table every entry of `W_clean` equals `W` (the
//!   cardless `W` DP already scores a solo player bust as 0 and only the double-bust draw
//!   continues, and the simulator does not count a draw as a bust: no LP loss, `total_busts`
//!   unchanged), so a leaf blend of the two cardless tables is a no-op.

use reflux_solver::shelf::base_distribution;
use reflux_solver::value::ContinuationTable;
use reflux_solver::value_clean::{CleanCache, CleanTable};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct ModelShelf {
    prob: f64,
    pairs: Vec<(i32, i32, f64)>,
}

fn model_shelves() -> Vec<ModelShelf> {
    base_distribution()
        .into_iter()
        .map(|(key, prob)| {
            let vals = [key[0].abv().unwrap_or(1), key[1].abv().unwrap_or(1), key[2].abv().unwrap_or(1)];
            let mut pairs: Vec<(i32, i32, f64)> = Vec::new();
            for i in 0..3 {
                for j in 0..3 {
                    if i == j {
                        continue;
                    }
                    let (pa, fa) = (vals[i], vals[j]);
                    if let Some(slot) = pairs.iter_mut().find(|o| o.0 == pa && o.1 == fa) {
                        slot.2 += 1.0 / 6.0;
                    } else {
                        pairs.push((pa, fa, 1.0 / 6.0));
                    }
                }
            }
            ModelShelf { prob, pairs }
        })
        .collect()
}

fn draw_shelf(rng: &mut Rng, shelves: &[ModelShelf]) -> usize {
    let u = rng.unit();
    let mut acc = 0.0;
    for (i, s) in shelves.iter().enumerate() {
        acc += s.prob;
        if u < acc {
            return i;
        }
    }
    shelves.len() - 1
}

fn draw_pair(rng: &mut Rng, shelf: &ModelShelf) -> (i32, i32) {
    let u = rng.unit();
    let mut acc = 0.0;
    for &(pa, fa, p) in &shelf.pairs {
        acc += p;
        if u < acc {
            return (pa, fa);
        }
    }
    let last = shelf.pairs.last().unwrap();
    (last.0, last.1)
}

/// Clean-round value of keeping shelf `si` at `(p, f)` under the table's draw value.
fn q_keep(table: &CleanTable, shelves: &[ModelShelf], si: usize, p: i32, f: i32) -> f64 {
    let pm = table.p_max;
    let fm = table.f_max;
    let d = table.get(0, 0);
    let mut q = 0.0;
    for &(pa, fa, prob) in &shelves[si].pairs {
        let np = p + pa;
        let nf = f + fa;
        let player_bust = np >= pm;
        let fam_bust = nf >= fm;
        let v = if fam_bust {
            if player_bust {
                d
            } else {
                1.0
            }
        } else if player_bust {
            0.0
        } else {
            table.get(np, nf)
        };
        q += prob * v;
    }
    q
}

fn r_no_change(table: &CleanTable, shelves: &[ModelShelf], p: i32, f: i32) -> f64 {
    shelves
        .iter()
        .enumerate()
        .map(|(si, s)| s.prob * q_keep(table, shelves, si, p, f))
        .sum()
}

/// Monte Carlo policy evaluation of the clean model from (0, 0).
fn mc_clean_win_rate(table: &CleanTable, shelves: &[ModelShelf], episodes: u64, seed: u64) -> (f64, f64) {
    let pm = table.p_max;
    let fm = table.f_max;
    let mut rng = Rng(seed);
    let mut wins = 0u64;
    let mut decided = 0u64;
    for _ in 0..episodes {
        let (mut p, mut f) = (0i32, 0i32);
        loop {
            // Free Change: keep the dealt shelf if its value is at least the redraw value.
            let s0 = draw_shelf(&mut rng, shelves);
            let r = r_no_change(table, shelves, p, f);
            let keep = if q_keep(table, shelves, s0, p, f) >= r {
                s0
            } else {
                draw_shelf(&mut rng, shelves)
            };
            let (pa, fa) = draw_pair(&mut rng, &shelves[keep]);
            let np = p + pa;
            let nf = f + fa;
            let player_bust = np >= pm;
            let fam_bust = nf >= fm;
            if fam_bust && !player_bust {
                wins += 1;
                decided += 1;
                break;
            }
            if player_bust && !fam_bust {
                decided += 1;
                break;
            }
            if player_bust && fam_bust {
                // Draw rematch: the round restarts, no bust is counted.
                p = 0;
                f = 0;
                continue;
            }
            p = np;
            f = nf;
        }
    }
    let rate = wins as f64 / episodes as f64;
    let se = (rate * (1.0 - rate) / episodes as f64).sqrt();
    let _ = decided;
    (rate, se)
}

#[test]
fn clean_table_matches_model_rollout() {
    let shelves = model_shelves();
    let total: f64 = shelves.iter().map(|s| s.prob).sum();
    assert!((total - 1.0).abs() < 1e-9, "base shelf distribution must sum to 1, got {total}");
    for (pm, fm, episodes, seed) in [(9, 9, 400_000u64, 0x5eed_1234u64), (10, 12, 400_000u64, 0x0dd_c0ffeeu64)] {
        let table = CleanTable::compute(pm, fm);
        let model = table.get(0, 0);
        let (rate, se) = mc_clean_win_rate(&table, &shelves, episodes, seed);
        let diff = (rate - model).abs();
        assert!(
            diff < 4.5 * se + 1e-4,
            "W_clean(0,0)={model:.5} for ({pm},{fm}) but model rollout gives {rate:.5} +- {se:.5} ({episodes} episodes)"
        );
    }
}

#[test]
fn clean_equals_w_everywhere() {
    let clean = CleanTable::compute(20, 27);
    let w = ContinuationTable::compute(20, 27);
    for p in 0..20 {
        for f in 0..27 {
            let c = clean.get(p, f);
            let v = w.get(p, f);
            assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            assert!(
                (c - v).abs() < 1e-12,
                "W_clean {c} != W {v} at ({p},{f}); the cardless W DP already is the clean-round value"
            );
        }
    }
    assert!(clean.get(0, 0) > 0.0, "clean win chance from 0-0 must be positive");
    assert!(
        CleanTable::compute(15, 15).get(0, 0) > 0.5,
        "clean win chance from 0-0 with equal maxes should exceed 50%"
    );

    // The cache serves the same values as a direct table.
    let cache = CleanCache::new();
    for (p, f) in [(0, 0), (3, 7), (19, 26)] {
        assert_eq!(cache.w_clean(20, 27, p, f), clean.get(p, f));
    }
    for (pm, fm) in [(9, 9), (10, 10), (20, 27)] {
        let t0 = std::time::Instant::now();
        let c = CleanTable::compute(pm, fm);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        let w = ContinuationTable::compute(pm, fm);
        println!(
            "({pm},{fm}): W(0,0)={:.6} W_clean(0,0)={:.6} max|diff|={:.2e} compute={dt:.1} ms",
            w.get(0, 0),
            c.get(0, 0),
            (0..pm).flat_map(|p| (0..fm).map(move |f| (p, f))).map(|(p, f)| (c.get(p, f) - w.get(p, f)).abs()).fold(0.0f64, f64::max)
        );
    }
}
