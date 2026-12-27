//! Request entry point: normalise `StateInput`, run the turn solver, and add the Change analysis.
//!
//! * `api::solve` keeps the legacy model (no next-turn draws, no Trick Tax spend, Doping and
//!   Resetting Shot not searched) unless the input carries a `run` context, in which case it
//!   runs the full model against the round-win continuation table.
//! * `api::solve_with_value` always runs the full model against a caller-supplied
//!   [`TurnValue`] (for example a campaign rest-of-run value).

use crate::data::{trick_index, GlassKind, RuleSet, NUM_TRICKS, T_CHECK, T_COOL_OFF, T_DOUBLE_FIST, T_DOPING, T_RESETTING_SHOT};
use crate::solver::{self, Glass};
use crate::types::*;
use crate::value::ContinuationCache;
use crate::{change, SOLVER_NAME, SOLVER_VERSION};

/// Validate and convert the shelf strings, keeping house-special identity.
pub fn parse_shelf_glasses(input: &StateInput) -> Result<[Glass; 3], String> {
    if input.shelf.len() != 3 {
        return Err(format!("shelf needs exactly 3 drinks, got {}", input.shelf.len()));
    }
    let mut glasses = [Glass::plain(GlassKind::M); 3];
    for (i, raw) in input.shelf.iter().enumerate() {
        glasses[i] = Glass::from_key(raw)
            .ok_or_else(|| format!("unknown drink in shelf: '{raw}'"))?;
    }
    glasses.sort();
    Ok(glasses)
}

/// Validate and convert the shelf strings. Returns the sorted shelf multiset (ABV classes only).
pub fn parse_shelf(input: &StateInput) -> Result<[GlassKind; 3], String> {
    let g = parse_shelf_glasses(input)?;
    Ok([g[0].kind, g[1].kind, g[2].kind])
}

/// Convert the optional revealed positions and check them against the shelf glasses.
///
/// A revealed house-special name must match that exact glass on the shelf; a generic key
/// (`+1`, `+5`, `hellmouth`, `hellquila`, `M`, `Q`, ...) matches any glass of that class and is
/// treated as "any glass of this class" in the belief.
pub fn parse_revealed_glasses(
    input: &StateInput,
    shelf: &[Glass; 3],
) -> Result<[Option<Glass>; 3], String> {
    let mut out: [Option<Glass>; 3] = [None; 3];
    let mut avail: Vec<Glass> = shelf.to_vec();
    for i in 0..3 {
        let Some(raw) = &input.revealed[i] else { continue };
        let g = Glass::from_key(raw)
            .ok_or_else(|| format!("unknown drink in revealed[{i}]: '{raw}'"))?;
        let pos = if g.has_special() {
            avail.iter().position(|&s| s == g)
        } else {
            avail.iter().position(|&s| s.kind == g.kind)
        };
        match pos {
            Some(p) => {
                avail.remove(p);
                out[i] = Some(g);
            }
            None => {
                return Err(format!(
                    "revealed positions do not match the shelf: a revealed glass is not on the shelf ({:?})",
                    input.revealed
                ));
            }
        }
    }
    Ok(out)
}

/// Class-only wrapper kept for callers that only know `GlassKind`.
pub fn parse_revealed(
    input: &StateInput,
    shelf: &[GlassKind; 3],
) -> Result<[Option<GlassKind>; 3], String> {
    let glasses = [
        Glass::plain(shelf[0]),
        Glass::plain(shelf[1]),
        Glass::plain(shelf[2]),
    ];
    let r = parse_revealed_glasses(input, &glasses)?;
    Ok([r[0].map(|g| g.kind), r[1].map(|g| g.kind), r[2].map(|g| g.kind)])
}

/// Convert hand counts and base ranks into fixed-size arrays.
pub fn parse_hand(input: &StateInput) -> Result<([u32; NUM_TRICKS], [u8; NUM_TRICKS]), String> {
    let mut hand = [0u32; NUM_TRICKS];
    let mut ranks = [0u8; NUM_TRICKS];
    for (key, count) in &input.hand {
        let idx = trick_index(key).ok_or_else(|| format!("unknown trick in hand: '{key}'"))?;
        hand[idx] = hand[idx].saturating_add(*count);
    }
    for (key, rank) in &input.ranks {
        let idx = trick_index(key).ok_or_else(|| format!("unknown trick in ranks: '{key}'"))?;
        if *rank > 3 {
            return Err(format!("rank for '{key}' must be 0..3 (Lv.1..Lv.MAX)"));
        }
        ranks[idx] = *rank;
    }
    Ok((hand, ranks))
}

/// Convert unlocked special drink keys into shelf classes (for the Change odds).
pub fn parse_unlocked(list: &[String]) -> Result<Vec<GlassKind>, String> {
    let mut out = Vec::new();
    for raw in list {
        let g = Glass::from_key(raw)
            .ok_or_else(|| format!("unknown drink in unlocked: '{raw}'"))?;
        match g.kind {
            GlassKind::M | GlassKind::Q => out.push(g.kind),
            _ => {
                return Err(format!(
                    "unlocked only lists house-special drinks (1 or 5 ABV), got '{raw}'"
                ))
            }
        }
    }
    Ok(out)
}

/// Trick indices of the guaranteed cards of the unlocked house specials (Resetting Shot pool).
pub fn parse_unlocked_tricks(list: &[String]) -> Result<Vec<usize>, String> {
    let mut out: Vec<usize> = Vec::new();
    for raw in list {
        let g = Glass::from_key(raw)
            .ok_or_else(|| format!("unknown drink in unlocked: '{raw}'"))?;
        match g.kind {
            GlassKind::M | GlassKind::Q => {}
            _ => {
                return Err(format!(
                    "unlocked only lists house-special drinks (1 or 5 ABV), got '{raw}'"
                ))
            }
        }
        if let Some(t) = g.special_trick() {
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    Ok(out)
}

struct ParsedInput {
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    hand: [u32; NUM_TRICKS],
    ranks: [u8; NUM_TRICKS],
    unlocked: Vec<GlassKind>,
    unlocked_tricks: Vec<usize>,
    rules: RuleSet,
}

fn validate(input: &StateInput) -> Result<(), String> {
    if input.you.max < 1 {
        return Err("you.max must be at least 1".into());
    }
    if input.femme.max < 1 {
        return Err("femme.max must be at least 1".into());
    }
    if input.you.alcohol < 0 || input.femme.alcohol < 0 {
        return Err("alcohol values cannot be negative".into());
    }
    if input.passive.liver < 0 || input.passive.buzz < 0 {
        return Err("passive.liver and passive.buzz cannot be negative".into());
    }
    if let Some(ci) = &input.change {
        if ci.include && (ci.free < 0 || ci.paid < 0 || ci.coins < 0 || ci.base < 1) {
            return Err("change needs free >= 0, paid >= 0, coins >= 0 and base >= 1".into());
        }
    }
    if let Some(run) = &input.run {
        if !(1..=7).contains(&run.hand_limit) {
            return Err("run.hand_limit must be 1..=7".into());
        }
        if run.discard_coin_per_card < 0 {
            return Err("run.discard_coin_per_card cannot be negative".into());
        }
        if run.coins < 0 || run.gauge < 0 {
            return Err("run.coins and run.gauge cannot be negative".into());
        }
    }
    Ok(())
}

fn parse_input(input: &StateInput) -> Result<ParsedInput, String> {
    let shelf = parse_shelf_glasses(input)?;
    let revealed = parse_revealed_glasses(input, &shelf)?;
    let (hand, ranks) = parse_hand(input)?;
    let unlocked = parse_unlocked(&input.unlocked)?;
    let unlocked_tricks = parse_unlocked_tricks(&input.unlocked)?;
    let rules: RuleSet = input.rules.to_ruleset();
    Ok(ParsedInput { shelf, revealed, hand, ranks, unlocked, unlocked_tricks, rules })
}

fn build_cfg(input: &StateInput, p: &ParsedInput) -> TurnConfig {
    TurnConfig {
        p_alc: input.you.alcohol,
        p_max: input.you.max,
        f_alc: input.femme.alcohol,
        f_max: input.femme.max,
        rules: p.rules,
        hand: p.hand,
        ranks: p.ranks,
        hand_offset: input.passive.buzz - input.passive.liver,
        unlocked: p.unlocked.clone(),
    }
}

/// Legacy solve: no `run` context. Keeps the historical model and results.
fn solve_legacy(input: &StateInput) -> Result<SolveOutput, String> {
    validate(input)?;
    let p = parse_input(input)?;

    let mut warnings = Vec::new();
    if p.hand[T_DOPING] > 0 {
        warnings.push(
            "Doping only queues Demon's Liver draws for later turns; the legacy turn model does not value it. Add a `run` context (or call solve_with_value) for the full model."
                .to_string(),
        );
    }
    if p.hand[T_RESETTING_SHOT] > 0 {
        warnings.push(
            "Resetting Shot rerolls your active cards and is not part of the legacy turn model. Add a `run` context (or call solve_with_value) for the full model."
                .to_string(),
        );
    }
    if p.rules.trick_tax && input.change.as_ref().is_some_and(|c| c.include) {
        warnings.push(
            "Trick Tax spends coins on each card you play; the legacy Change comparison ignores that spend. Add a `run` context for the full model."
                .to_string(),
        );
    }
    if input.you.alcohol >= input.you.max {
        warnings.push("You are already at or over your max; any drink busts you unless it lowers your alcohol.".to_string());
    }

    let cfg = build_cfg(input, &p);
    let shelf = [p.shelf[0].kind, p.shelf[1].kind, p.shelf[2].kind];
    let revealed = [
        p.revealed[0].map(|g| g.kind),
        p.revealed[1].map(|g| g.kind),
        p.revealed[2].map(|g| g.kind),
    ];

    let cont = ContinuationCache::new();
    let turn = solver::solve_turn(&cfg, shelf, revealed, &cont)?;

    let change_info = match &input.change {
        Some(ci) if ci.include => Some(change::analyze(&cfg, turn.ev, ci, &cont)),
        _ => None,
    };

    Ok(SolveOutput {
        ok: true,
        solver: SOLVER_NAME.to_string(),
        version: SOLVER_VERSION.to_string(),
        ev: turn.ev,
        outcomes: turn.outcomes,
        actions: turn.actions,
        plan: turn.plan,
        change: change_info,
        warnings,
    })
}

/// Full-model solve against a caller-supplied rest-of-run value.
///
/// Doping, Resetting Shot, Trick Tax, next-turn card draws, hand-limit discards and the rule
/// gauge are modeled; the leaf state of every outcome is passed to `value`.
pub fn solve_with_value(input: &StateInput, value: &dyn TurnValue) -> Result<SolveOutput, String> {
    validate(input)?;
    let p = parse_input(input)?;
    let cfg = build_cfg(input, &p);

    let mut warnings = Vec::new();
    if input.you.alcohol >= input.you.max {
        warnings.push("You are already at or over your max; any drink busts you unless it lowers your alcohol.".to_string());
    }

    let run = input.run.clone().unwrap_or_default();
    // With no explicit run context, fall back to the Change input's coin count (0 if absent).
    let coins = match (&input.run, &input.change) {
        (Some(r), _) => r.coins.max(0),
        (None, Some(c)) => c.coins.max(0),
        (None, None) => 0,
    };
    let mut reset_pool = vec![T_CHECK, T_DOUBLE_FIST, T_COOL_OFF];
    reset_pool.extend(p.unlocked_tricks.iter().copied());
    reset_pool.sort_unstable();
    reset_pool.dedup();

    let opts = TurnOptions {
        coins,
        gauge: run.gauge.max(0),
        hand_limit: if run.hand_limit >= 1 { run.hand_limit } else { 1 },
        discard_coin_per_card: run.discard_coin_per_card.max(0),
        reset_pool,
        legacy: false,
    };

    let turn = solver::solve_turn_with(&cfg, p.shelf, p.revealed, value, &opts)?;

    // When the run context is present it is the single coin pool: the Change analysis uses it.
    let change_info = match &input.change {
        Some(ci) if ci.include => {
            let mut ci2 = ci.clone();
            if input.run.is_some() {
                ci2.coins = coins;
            }
            Some(change::analyze_with(&cfg, turn.ev, &ci2, value, &opts))
        }
        _ => None,
    };

    Ok(SolveOutput {
        ok: true,
        solver: SOLVER_NAME.to_string(),
        version: SOLVER_VERSION.to_string(),
        ev: turn.ev,
        outcomes: turn.outcomes,
        actions: turn.actions,
        plan: turn.plan,
        change: change_info,
        warnings,
    })
}

/// Solve one state. This is the single entry point used by the CLI, the HTTP API and tests.
///
/// Without a `run` context this keeps the legacy model; with a `run` context it runs the full
/// model against the round-win continuation table (`solver::RoundWinValue`).
pub fn solve(input: &StateInput) -> Result<SolveOutput, String> {
    if input.run.is_some() {
        let cont = ContinuationCache::new();
        let value = solver::RoundWinValue::new(&cont);
        return solve_with_value(input, &value);
    }
    solve_legacy(input)
}
