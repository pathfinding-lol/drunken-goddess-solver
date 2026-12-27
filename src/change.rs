//! Lock in vs Change analysis: expected value of rerolling the shelf, including further Changes.
//!
//! Model (Ver.1.0.2):
//! * A Change regenerates the whole 6-drink deck and deals a new 3-glass shelf. The shelf odds
//!   follow the decoded `SetupDrinkDeck` / `sample_single_drink` / `apply_drink_transforms`:
//!   pattern weights 45/45/5/5, base-vs-special weights with a base floor of 60, house-special
//!   weight 50 per tier, then the active rule transforms (Water Chaser, Hellspirytus, Astaquila,
//!   Sudden Death, Armageddon).
//! * The first Change(s) each turn are free (`free` free Changes left); each paid Change costs
//!   `(paid + 1) * base * coin_multiplier`, where `paid` counts paid Changes already bought this
//!   turn and `coin_multiplier` is 1 / 2 / 3 (Triple > Double > none).
//! * Each possible shelf is scored by the same exact turn solver (`solver::solve_turn`) with no
//!   revealed positions, and a turn that survives uses the exact no-card continuation value.
//!   Future card draws, future Femme rules and Trick Tax coin spend are not valued.
//! * `analyze_with` is the full-model variant: each shelf is scored by `solver::solve_turn_with`
//!   against a caller-supplied `TurnValue`, with Trick Tax spend, Doping, Resetting Shot,
//!   next-turn card draws, hand-limit discards and the rule gauge modeled, and lock values are
//!   re-solved for the coins left after each paid Change. Changed shelves are built from their
//!   ABV classes, so the guaranteed next-turn card of a special glass is not known for a
//!   hypothetical changed shelf (it is modeled for the shelf you already hold).
//!
//! The player sees the shelf before choosing Lock in or Change, so the value of a random shelf
//! with the option to Change is `sum_shelf p_s * max(lock_s, value_of_changing)`.

use crate::shelf::{self, ShelfKey};
use crate::solver::{self, Glass};
use crate::types::{
    ChangeInfo, ChangeInput, ContinuationLookup, ShelfOdds, TurnConfig, TurnOptions, TurnValue,
};
use std::collections::HashMap;

/// Maximum number of shelves listed in `ChangeInfo.shelves` (odds always use the full table).
pub const MAX_LISTED_SHELVES: usize = 15;

/// Pure DP core for the repeated-Change decision.
///
/// `shelves` is a list of `(probability, lock value)` pairs (probabilities should sum to 1).
/// Returns the expected value at the board phase *before* seeing the shelf, with `free` free
/// Changes left, `paid` paid Changes already bought this turn, reroll base cost `base`,
/// coin multiplier `mult` and `coins` left. Memoised on `(free, paid, coins)`.
pub fn dp_value(
    shelves: &[(f64, f64)],
    free: i32,
    paid: i32,
    base: i32,
    mult: i32,
    coins: i32,
    memo: &mut HashMap<(i32, i32, i32), f64>,
) -> f64 {
    let free = free.max(0);
    let paid = paid.max(0);
    let coins = coins.max(0);
    let key = (free, paid, coins);
    if let Some(v) = memo.get(&key) {
        return *v;
    }
    let base = base.max(1) as i64;
    let mult = mult.max(1) as i64;

    // Value of choosing "Change" right now (before seeing the new shelf).
    let next: Option<f64> = if free > 0 {
        Some(dp_value(
            shelves,
            free - 1,
            paid,
            base as i32,
            mult as i32,
            coins,
            memo,
        ))
    } else {
        let cost = (paid as i64 + 1) * base * mult;
        if coins as i64 >= cost {
            Some(dp_value(
                shelves,
                0,
                paid + 1,
                base as i32,
                mult as i32,
                coins - cost as i32,
                memo,
            ))
        } else {
            None
        }
    };

    let v: f64 = shelves
        .iter()
        .map(|(p, lock)| {
            let option = match next {
                Some(n) => lock.max(n),
                None => *lock,
            };
            p * option
        })
        .sum();
    memo.insert(key, v);
    v
}

/// Value of choosing Change right now from `(free, paid, coins)`.
///
/// Returns `(change_ev, next_cost)`:
/// * `change_ev` is `None` when no Change is available now (no free Changes and not enough coins).
/// * `next_cost` is the coin cost of the next Change (0 when the next one is free).
pub fn change_now_value(
    shelves: &[(f64, f64)],
    free: i32,
    paid: i32,
    base: i32,
    mult: i32,
    coins: i32,
    memo: &mut HashMap<(i32, i32, i32), f64>,
) -> (Option<f64>, i32) {
    let free = free.max(0);
    let paid = paid.max(0);
    let coins = coins.max(0);
    let base = base.max(1) as i64;
    let mult = mult.max(1) as i64;
    let cost = (paid as i64 + 1) * base * mult;
    let next_cost = cost.min(i32::MAX as i64) as i32;

    if free > 0 {
        let ev = dp_value(
            shelves,
            free - 1,
            paid,
            base as i32,
            mult as i32,
            coins,
            memo,
        );
        (Some(ev), 0)
    } else if coins as i64 >= cost {
        let ev = dp_value(
            shelves,
            0,
            paid + 1,
            base as i32,
            mult as i32,
            coins - cost as i32,
            memo,
        );
        (Some(ev), next_cost)
    } else {
        (None, next_cost)
    }
}

/// Analyse whether to Lock in the current shelf or pay for a Change.
pub fn analyze(
    cfg: &TurnConfig,
    current_lock_ev: f64,
    change: &ChangeInput,
    cont: &dyn ContinuationLookup,
) -> ChangeInfo {
    let mult = cfg.rules.rule_mult().max(1);
    let base = change.base.max(1);
    let free = change.free.max(0);
    let paid = change.paid.max(0);
    let coins = change.coins.max(0);

    // 1. Shelf odds after a Change (exact Ver.1.0.2 dealing with active rule transforms).
    let dist = shelf::distribution(&cfg.rules, &cfg.unlocked);

    // Merge duplicate keys defensively, drop invalid entries, normalise.
    let mut merged: HashMap<ShelfKey, f64> = HashMap::new();
    for (key, p) in dist {
        if p.is_finite() && p > 0.0 {
            *merged.entry(key).or_insert(0.0) += p;
        }
    }
    let total: f64 = merged.values().sum();
    let mut entries: Vec<(ShelfKey, f64)> = if total > 0.0 {
        merged.into_iter().map(|(k, p)| (k, p / total)).collect()
    } else {
        // Fallback: the four base patterns, in case the shelf table is unavailable.
        shelf::base_distribution()
    };
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 2. Lock value of every possible shelf (no revealed positions).
    let mut lock_cache: HashMap<ShelfKey, f64> = HashMap::new();
    let mut failed = 0usize;
    let mut table: Vec<(ShelfKey, f64, f64)> = Vec::with_capacity(entries.len());
    for (key, p) in &entries {
        let lock = *lock_cache.entry(*key).or_insert_with(|| {
            match solver::solve_turn(cfg, *key, [None, None, None], cont) {
                Ok(res) if res.ev.is_finite() => res.ev,
                _ => f64::NAN,
            }
        });
        if lock.is_finite() {
            table.push((*key, *p, lock));
        } else {
            failed += 1;
        }
    }
    let kept_mass: f64 = table.iter().map(|(_, p, _)| *p).sum();
    if kept_mass > 0.0 {
        for e in &mut table {
            e.1 /= kept_mass;
        }
    }
    let table_empty = table.is_empty();

    // 3. Repeated-Change DP.
    let dp_table: Vec<(f64, f64)> = table.iter().map(|(_, p, lock)| (*p, *lock)).collect();
    let mut memo: HashMap<(i32, i32, i32), f64> = HashMap::new();
    let (change_ev, next_cost) = if table_empty {
        let cost = ((paid as i64 + 1) * base as i64 * mult as i64).min(i32::MAX as i64) as i32;
        (None, cost)
    } else {
        change_now_value(&dp_table, free, paid, base, mult, coins, &mut memo)
    };

    let verdict = match change_ev {
        Some(cev) if cev > current_lock_ev + 1e-9 => "change",
        Some(_) => "lock",
        None => "none",
    };

    // 4. Shelves table for display (probability order; capped).
    let total_shelves = table.len();
    let mut shelves: Vec<ShelfOdds> = table
        .iter()
        .map(|(key, p, lock)| ShelfOdds {
            shelf: key.iter().map(|g| g.label().to_string()).collect(),
            prob: *p,
            lock_ev: *lock,
        })
        .collect();
    let truncated = shelves.len() > MAX_LISTED_SHELVES;
    if truncated {
        shelves.truncate(MAX_LISTED_SHELVES);
    }

    // 5. Notes.
    let mut note = String::from(
        "Change model: exact Ver.1.0.2 shelf dealing for your unlocked specials and the active rule \
         transforms; repeated Changes are allowed while coins last, each paid Change costing \
         (paid + 1) x base x coin multiplier. Each shelf is scored by the same exact turn solver; \
         turns that survive use the exact no-card continuation value, so future card draws, future \
         Femme rules and Trick Tax coin spend are not valued.",
    );
    if truncated {
        note.push_str(&format!(
            " Showing the top {MAX_LISTED_SHELVES} of {total_shelves} shelves."
        ));
    }
    if failed > 0 {
        note.push_str(&format!(
            " {failed} shelf outcome(s) could not be scored and were left out of the odds."
        ));
    }
    if table_empty {
        note.push_str(" No shelf could be scored; the Change value is unavailable.");
    }

    ChangeInfo {
        lock_ev: current_lock_ev,
        change_ev,
        verdict: verdict.to_string(),
        free_left: free,
        next_cost,
        shelves,
        note,
    }
}

// ---------------------------------------------------------------------------
// Full-model Change analysis (rest-of-run value + Trick Tax / draws / gauge)
// ---------------------------------------------------------------------------

struct FullChangeDp<'a> {
    cfg: &'a TurnConfig,
    value: &'a dyn TurnValue,
    opts: &'a TurnOptions,
    mult: i32,
    base: i32,
    shelves: Vec<([Glass; 3], f64)>,
    lock_memo: HashMap<([Glass; 3], i32), f64>,
    dp_memo: HashMap<(i32, i32, i32), f64>,
}

impl<'a> FullChangeDp<'a> {
    /// Lock value of `shelf` with `coins` left in the turn coin pool. Memoised per coin count
    /// because Trick Tax spend and the coin value in the leaf depend on the coins available.
    fn lock(&mut self, shelf: &[Glass; 3], coins: i32) -> f64 {
        let coins = coins.max(0);
        if let Some(v) = self.lock_memo.get(&(*shelf, coins)) {
            return *v;
        }
        let mut o = self.opts.clone();
        o.coins = coins;
        o.legacy = false;
        let v = match solver::solve_turn_with(self.cfg, *shelf, [None, None, None], self.value, &o) {
            Ok(r) if r.ev.is_finite() => r.ev,
            _ => f64::NAN,
        };
        self.lock_memo.insert((*shelf, coins), v);
        v
    }

    /// Expected value before seeing the shelf, with `free` free Changes left, `paid` paid
    /// Changes already bought and `coins` left in the pool.
    fn dp(&mut self, free: i32, paid: i32, coins: i32) -> f64 {
        let free = free.max(0);
        let paid = paid.max(0);
        let coins = coins.max(0);
        let key = (free, paid, coins);
        if let Some(v) = self.dp_memo.get(&key) {
            return *v;
        }
        let cost = (paid as i64 + 1) * self.base as i64 * self.mult as i64;
        let next: Option<f64> = if free > 0 {
            Some(self.dp(free - 1, paid, coins))
        } else if coins as i64 >= cost {
            Some(self.dp(0, paid + 1, coins - cost as i32))
        } else {
            None
        };
        let mut v = 0.0;
        for i in 0..self.shelves.len() {
            let (shelf, p) = self.shelves[i];
            let l = self.lock(&shelf, coins);
            let l = if l.is_finite() { l } else { 0.0 };
            let option = match next {
                Some(n) => l.max(n),
                None => l,
            };
            v += p * option;
        }
        self.dp_memo.insert(key, v);
        v
    }

    /// Value of choosing Change right now: `(change_ev, next_cost)` with the same semantics as
    /// `change_now_value` (next_cost is 0 when the next Change is free).
    fn change_now(&mut self, free: i32, paid: i32, coins: i32) -> (Option<f64>, i32) {
        let free = free.max(0);
        let paid = paid.max(0);
        let coins = coins.max(0);
        let cost = (paid as i64 + 1) * self.base as i64 * self.mult as i64;
        let next_cost = cost.min(i32::MAX as i64) as i32;
        if free > 0 {
            (Some(self.dp(free - 1, paid, coins)), 0)
        } else if coins as i64 >= cost {
            (Some(self.dp(0, paid + 1, coins - cost as i32)), next_cost)
        } else {
            (None, next_cost)
        }
    }
}

/// Full-model Lock in vs Change analysis against a rest-of-run value.
///
/// The shelf distribution is the exact decoded Ver.1.0.2 dealing distribution for the active
/// rules and the unlocked house specials (by ABV class). Every shelf is scored with
/// `solver::solve_turn_with` and `opts` (Trick Tax spend, Doping, Resetting Shot, draws, hand
/// limit, gauge), and the repeated-Change DP re-solves the lock values for the coins that remain
/// after each paid Change.
///
/// `change.coins` is the coin pool shared by Changes and Trick Tax spend. When `api` runs with a
/// `run` context, it passes the run coins here.
pub fn analyze_with(
    cfg: &TurnConfig,
    current_lock_ev: f64,
    change: &ChangeInput,
    value: &dyn TurnValue,
    opts: &TurnOptions,
) -> ChangeInfo {
    let mult = cfg.rules.rule_mult().max(1);
    let base = change.base.max(1);
    let free = change.free.max(0);
    let paid = change.paid.max(0);
    let coins = change.coins.max(0);

    // 1. Shelf odds after a Change (exact Ver.1.0.2 dealing with active rule transforms).
    let dist = shelf::distribution(&cfg.rules, &cfg.unlocked);
    let mut merged: HashMap<ShelfKey, f64> = HashMap::new();
    for (key, p) in dist {
        if p.is_finite() && p > 0.0 {
            *merged.entry(key).or_insert(0.0) += p;
        }
    }
    let total: f64 = merged.values().sum();
    let mut entries: Vec<(ShelfKey, f64)> = if total > 0.0 {
        merged.into_iter().map(|(k, p)| (k, p / total)).collect()
    } else {
        shelf::base_distribution()
    };
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 2. Lock value of every possible shelf at the starting coins. Changed shelves are built
    // from their ABV classes (no guaranteed-special-card identity before the deal).
    let mut dp = FullChangeDp {
        cfg,
        value,
        opts,
        mult,
        base,
        shelves: Vec::new(),
        lock_memo: HashMap::new(),
        dp_memo: HashMap::new(),
    };
    let mut failed = 0usize;
    let mut table: Vec<([Glass; 3], f64, f64)> = Vec::with_capacity(entries.len());
    for (key, p) in &entries {
        let shelf = [Glass::plain(key[0]), Glass::plain(key[1]), Glass::plain(key[2])];
        let lock = dp.lock(&shelf, coins);
        if lock.is_finite() {
            table.push((shelf, *p, lock));
        } else {
            failed += 1;
        }
    }
    let kept_mass: f64 = table.iter().map(|(_, p, _)| *p).sum();
    if kept_mass > 0.0 {
        for e in &mut table {
            e.1 /= kept_mass;
        }
    }
    let table_empty = table.is_empty();
    dp.shelves = table.iter().map(|(s, p, _)| (*s, *p)).collect();

    // 3. Repeated-Change DP with coin-dependent lock values.
    let (change_ev, next_cost) = if table_empty {
        let cost = ((paid as i64 + 1) * base as i64 * mult as i64).min(i32::MAX as i64) as i32;
        (None, cost)
    } else {
        dp.change_now(free, paid, coins)
    };
    let verdict = match change_ev {
        Some(cev) if cev > current_lock_ev + 1e-9 => "change",
        Some(_) => "lock",
        None => "none",
    };

    // 4. Shelves table for display (probability order; capped).
    let total_shelves = table.len();
    let mut shelves: Vec<ShelfOdds> = table
        .iter()
        .map(|(shelf, p, lock)| ShelfOdds {
            shelf: shelf.iter().map(|g| g.kind.label().to_string()).collect(),
            prob: *p,
            lock_ev: *lock,
        })
        .collect();
    let truncated = shelves.len() > MAX_LISTED_SHELVES;
    if truncated {
        shelves.truncate(MAX_LISTED_SHELVES);
    }

    // 5. Notes.
    let mut note = String::from(
        "Full-model Change analysis: exact Ver.1.0.2 shelf dealing for your unlocked specials and the active rule transforms; repeated Changes are allowed while coins last, each paid Change costing (paid + 1) x base x coin multiplier. Each shelf is scored by the exact turn solver against your rest-of-run value, with Trick Tax spend, Doping, Resetting Shot, next-turn card draws, hand-limit discards and the rule gauge modeled; lock values are re-solved for the coins left after each Change. Changed shelves are built from their ABV classes, so a special's guaranteed next-turn card is not known before the shelf is dealt.",
    );
    if truncated {
        note.push_str(&format!(
            " Showing the top {MAX_LISTED_SHELVES} of {total_shelves} shelves."
        ));
    }
    if failed > 0 {
        note.push_str(&format!(
            " {failed} shelf outcome(s) could not be scored and were left out of the odds."
        ));
    }
    if table_empty {
        note.push_str(" No shelf could be scored; the Change value is unavailable.");
    }

    ChangeInfo {
        lock_ev: current_lock_ev,
        change_ev,
        verdict: verdict.to_string(),
        free_left: free,
        next_cost,
        shelves,
        note,
    }
}
