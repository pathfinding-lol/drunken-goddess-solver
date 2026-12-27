//! Shared input/output types and interfaces between the solver modules.

use crate::data::RuleSet;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PlayerInput {
    pub alcohol: i32,
    pub max: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PassiveInput {
    /// Total levels of Demon's Liver cards in hand (each level = -1 alcohol this turn).
    #[serde(default)]
    pub liver: i32,
    /// Total levels of Bad Buzz cards in hand (each level = +1 alcohol this turn).
    #[serde(default)]
    pub buzz: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RulesInput {
    pub double: bool,
    pub triple: bool,
    #[serde(alias = "demons_decree")]
    pub demons_decree: bool,
    #[serde(alias = "last_call")]
    pub last_call: bool,
    #[serde(alias = "femmes_blessing")]
    pub femmes_blessing: bool,
    #[serde(alias = "brain_fog")]
    pub brain_fog: bool,
    #[serde(alias = "trick_tax")]
    pub trick_tax: bool,
    #[serde(alias = "water_chaser")]
    pub water_chaser: bool,
    #[serde(alias = "hellspirytus_rule")]
    pub hellspirytus: bool,
    #[serde(alias = "astaquila_rule")]
    pub astaquila: bool,
    #[serde(alias = "sudden_death")]
    pub sudden_death: bool,
    #[serde(alias = "armageddon")]
    pub armageddon: bool,
}

impl RulesInput {
    pub fn to_ruleset(&self) -> RuleSet {
        RuleSet {
            double: self.double,
            triple: self.triple,
            demons_decree: self.demons_decree,
            last_call: self.last_call,
            femmes_blessing: self.femmes_blessing,
            brain_fog: self.brain_fog,
            trick_tax: self.trick_tax,
            water_chaser: self.water_chaser,
            hellspirytus: self.hellspirytus,
            astaquila: self.astaquila,
            sudden_death: self.sudden_death,
            armageddon: self.armageddon,
        }
    }
}

fn default_free() -> i32 {
    1
}
fn default_base() -> i32 {
    10
}
fn default_true() -> bool {
    true
}
fn default_hand_limit() -> i32 {
    7
}
fn default_discard_coin() -> i32 {
    20
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChangeInput {
    /// Free Changes left this turn. Default 1 (2 when any Femme rule is active, set by the UI).
    #[serde(default = "default_free")]
    pub free: i32,
    /// Paid Changes already bought this turn (the next paid one costs (paid + 1) x base x coin multiplier).
    #[serde(default)]
    pub paid: i32,
    /// Reroll base cost (level 1..4: 10/20/30/40, Challenge 50 or 60).
    #[serde(default = "default_base")]
    pub base: i32,
    #[serde(default)]
    pub coins: i32,
    /// Whether to compute the Change comparison.
    #[serde(default = "default_true")]
    pub include: bool,
}

/// Run-level context for the full turn model: coins, Femme's rule gauge and the hand limit.
///
/// All fields are optional; when the whole `run` object is absent from a `StateInput`,
/// `api::solve` keeps the legacy model (no Trick Tax spend, no next-turn draws).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RunContextInput {
    /// Coins available at the start of the turn (Trick Tax cost, Change affordability).
    pub coins: i32,
    /// Femme's rule gauge at the start of the turn. Her drinks this turn add
    /// `glasses x rule multiplier` (Double x2, Triple x3).
    pub gauge: i32,
    /// Maximum hand size after the draw (1..=7). Cards above it are discarded for coins.
    #[serde(default = "default_hand_limit")]
    pub hand_limit: i32,
    /// Coin refund per discarded excess card (base value; 20 in Ver.1.0.2, scaled by the
    /// Double/Triple coin multiplier).
    #[serde(default = "default_discard_coin")]
    pub discard_coin_per_card: i32,
}

impl Default for RunContextInput {
    fn default() -> Self {
        RunContextInput {
            coins: 0,
            gauge: 0,
            hand_limit: 7,
            discard_coin_per_card: 20,
        }
    }
}

/// One solver request: the full visible state at the start of a turn (board phase or trick phase).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateInput {
    pub you: PlayerInput,
    pub femme: PlayerInput,
    /// The three drinks on the shelf, any order. Canonical keys or shorthands (see `GlassKind::from_drink_key`).
    pub shelf: Vec<String>,
    /// Optional known positions (Left, Center, Right) for glasses already revealed by a Check.
    #[serde(default)]
    pub revealed: [Option<String>; 3],
    /// Cards in hand: trick key -> count.
    #[serde(default)]
    pub hand: BTreeMap<String, u32>,
    /// Soul-upgraded base rank 0..3 per trick key (Lv.1 = 0, Lv.MAX = 3). Default 0.
    #[serde(default)]
    pub ranks: BTreeMap<String, u8>,
    #[serde(default)]
    pub passive: PassiveInput,
    #[serde(default)]
    pub rules: RulesInput,
    /// Unlocked house-special drinks (canonical drink keys), used for the Change shelf odds.
    #[serde(default)]
    pub unlocked: Vec<String>,
    #[serde(default)]
    pub change: Option<ChangeInput>,
    /// Optional run context: switches `api::solve` to the full turn model (Trick Tax,
    /// Doping, Resetting Shot, next-turn card draws, hand-limit discards and rule gauge).
    #[serde(default)]
    pub run: Option<RunContextInput>,
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Outcomes {
    /// Round is won on this turn (Femme busts, you do not).
    pub win_now: f64,
    /// Part of `win_now` where Femme busts at max + 10 or more.
    pub overkill: f64,
    /// You bust on this turn (alone).
    pub bust: f64,
    /// Both bust: rematch, both reset to 0 and keep max penalties.
    pub draw: f64,
    /// Nobody busts: the round continues to the next turn.
    pub cont: f64,
}

/// One node of the recommended plan tree.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanNode {
    /// Human label, e.g. "Play Check on Left glass".
    pub label: String,
    /// "action" | "check" | "pick" | "proceed" | "done".
    pub kind: String,
    /// Probability of reaching this node along the line (1.0 at the root).
    pub prob: f64,
    /// Round win chance from this node.
    pub ev: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<PlanNode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcomes: Option<Outcomes>,
}

/// One candidate first action with its round win chance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActionOption {
    /// Short action label, e.g. "Check on Left", "Pick Center".
    pub label: String,
    /// Machine-readable kind: "proceed" | "check" | "doubleFist" | "coolOff" | "demonsBlessing"
    /// | "bell" | "breakthrough" | "heavenOrHell" | "pukeyKiss" | "doping" | "resettingShot"
    /// | "pick" | "pick2".
    pub kind: String,
    /// Round win chance when choosing this action now and playing optimally after it.
    pub ev: f64,
    /// Optional detail, e.g. "target: +5, want Hellspirytus".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShelfOdds {
    /// Sorted shelf, e.g. ["+1", "+1", "+5"].
    pub shelf: Vec<String>,
    /// Chance this shelf is dealt after a Change.
    pub prob: f64,
    /// Best round win chance if you lock in this shelf.
    pub lock_ev: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChangeInfo {
    /// Round win chance if you lock in the current shelf.
    pub lock_ev: f64,
    /// Expected round win chance if you Change now and then play optimally (includes later Changes).
    /// `None` when you cannot afford a Change.
    pub change_ev: Option<f64>,
    /// "lock" | "change" | "none".
    pub verdict: String,
    /// Free Changes left before the next Change.
    pub free_left: i32,
    /// Cost of the next Change (0 when the next one is free).
    pub next_cost: i32,
    /// Shelf distribution and per-shelf lock value after a Change (largest odds first).
    pub shelves: Vec<ShelfOdds>,
    /// Short explanation of the model and its limits.
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolveOutput {
    pub ok: bool,
    pub solver: String,
    pub version: String,
    /// Best round win probability from this state, with optimal play this turn.
    pub ev: f64,
    /// Outcome breakdown along the recommended line.
    pub outcomes: Outcomes,
    /// Candidate first actions, best first.
    pub actions: Vec<ActionOption>,
    /// Recommended plan tree (best action and its reveal branches).
    pub plan: PlanNode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<ChangeInfo>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Solver interfaces
// ---------------------------------------------------------------------------

/// Everything the turn solver needs besides the shelf and revealed positions.
#[derive(Clone, Debug)]
pub struct TurnConfig {
    pub p_alc: i32,
    pub p_max: i32,
    pub f_alc: i32,
    pub f_max: i32,
    pub rules: RuleSet,
    /// Counts per trick index (see `data::TRICKS` order).
    pub hand: [u32; crate::data::NUM_TRICKS],
    /// Soul-upgraded base rank 0..3 per trick index.
    pub ranks: [u8; crate::data::NUM_TRICKS],
    /// Sum of Bad Buzz levels minus sum of Demon's Liver levels in hand.
    pub hand_offset: i32,
    /// Unlocked house-special drinks (as kinds; only M/Q matter), for the Change shelf odds.
    pub unlocked: Vec<crate::data::GlassKind>,
}

/// Continuation value used when a turn ends without a bust.
///
/// `w(p_max, f_max, p_alc, f_alc)` is the round win chance at the start of the next turn
/// (fresh shelf, free Change available, no cards), with your current max `p_max`.
pub trait ContinuationLookup: Send + Sync {
    fn w(&self, p_max: i32, f_max: i32, p_alc: i32, f_alc: i32) -> f64;
    /// Value after a draw rematch: both reset to 0, max penalties kept.
    fn draw(&self, p_max: i32, f_max: i32) -> f64 {
        self.w(p_max, f_max, 0, 0)
    }
}

// ---------------------------------------------------------------------------
// Full-model leaf state and rest-of-run values
// ---------------------------------------------------------------------------

/// What happened at the end of the turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafOutcome {
    /// Femme busted and you did not: the round is won. `overkill` is true when she went at
    /// least 10 over her max.
    WinNow { overkill: bool },
    /// Nobody busted: the round goes on. The next-turn hand, gauge and coins are in `LeafState`.
    Continue,
    /// Both busted: draw rematch (both reset to 0, max penalties kept, hand kept).
    Draw,
    /// You busted alone (or Cool Off self-destruct / round-loss); the round is lost.
    Bust,
}

/// Cards in hand at the start of the next turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct LeafHand {
    /// Active trick cards kept and/or drawn, indexed by `data::TRICKS` order.
    pub active: [u32; crate::data::NUM_TRICKS],
    /// Demon's Liver cards created by Doping this turn: Lv.1..Lv.4 counts (-1..-4 each).
    pub livers: [u32; 4],
    /// Bad Buzz cards (+1 each). No modeled trick creates Bad Buzz, so this stays 0.
    pub buzz: u32,
}

impl LeafHand {
    /// Total cards in the hand.
    pub fn len(&self) -> u32 {
        self.active_count() + self.livers.iter().sum::<u32>() + self.buzz
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of active trick cards.
    pub fn active_count(&self) -> u32 {
        self.active.iter().sum()
    }

    /// Alcohol removed by the Demon's Liver cards (positive number: 1 per level).
    pub fn liver_total(&self) -> i32 {
        self.livers
            .iter()
            .enumerate()
            .map(|(i, c)| (i as i32 + 1) * *c as i32)
            .sum()
    }

    /// Total alcohol offset these passive cards add to the next turn (+buzz - livers).
    pub fn hand_offset(&self) -> i32 {
        self.buzz as i32 - self.liver_total()
    }
}

/// Complete post-turn state passed to a [`TurnValue`].
#[derive(Clone, Debug)]
pub struct LeafState {
    /// What happened this turn (must match the `outcome` argument of `TurnValue::value`).
    pub outcome: LeafOutcome,
    /// Your alcohol and max after the turn (0 alcohol on a draw rematch; max keeps penalties).
    pub you: PlayerInput,
    /// Femme's alcohol and max after the turn (0 alcohol on a draw rematch).
    pub femme: PlayerInput,
    /// Coins after Trick Tax spend and hand-limit discard refunds (victory coins and Change
    /// costs are outside the turn solver).
    pub coins: i32,
    /// Femme's rule gauge after her drinks this turn (start gauge + glasses x rule multiplier).
    /// 0 on WinNow / Bust / Draw leaves (the gauge resets when the round ends or rematches).
    pub gauge: i32,
    /// Hand for the next turn. Only `Continue` has drawn cards; `WinNow` and `Bust` have an
    /// empty hand; `Draw` keeps the unplayed active cards.
    pub hand: LeafHand,
}

/// Rest-of-run value of one turn outcome. The turn solver maximizes the expected value of
/// `value(outcome, leaf)` over every action, chance branch and belief world.
///
/// Implementations can price the round win (e.g. a learned campaign value), the next-turn
/// hand, coins, gauge and remaining lives however they like; the solver itself is agnostic.
pub trait TurnValue: Send + Sync {
    fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64;

    /// True when `value` ignores `leaf.hand` for every outcome. When true the solver can skip
    /// hand-distribution and discard-choice work that cannot change the value.
    fn hand_independent(&self) -> bool {
        false
    }

    /// Value of a `Continue` leaf with an empty hand (same value as `value(Continue, ...)`
    /// with a default `LeafHand`). Lets a hand-independent implementation avoid building a
    /// full `LeafState` on the hot path.
    fn continue_value(&self, you: PlayerInput, femme: PlayerInput, coins: i32, gauge: i32) -> f64 {
        let leaf = LeafState {
            outcome: LeafOutcome::Continue,
            you,
            femme,
            coins,
            gauge,
            hand: LeafHand::default(),
        };
        self.value(LeafOutcome::Continue, &leaf)
    }
}

/// Options for the full turn model (see `solver::solve_turn_with` and `change::analyze_with`).
#[derive(Clone, Debug)]
pub struct TurnOptions {
    /// Coins at the start of the turn. Trick Tax deducts `100 x rule multiplier` per trick
    /// played; cards you cannot pay for are not legal.
    pub coins: i32,
    /// Femme's rule gauge at the start of the turn.
    pub gauge: i32,
    /// Hand limit applied after the draw; <= 0 disables the limit/discard model.
    pub hand_limit: i32,
    /// Base coin refund per discarded excess card (20 in Ver.1.0.2), scaled by the
    /// Double/Triple rule multiplier when it is paid out.
    pub discard_coin_per_card: i32,
    /// Active trick indices Resetting Shot can roll. The base pool is Check, Double-Fist and
    /// Cool Off; add the special card trick index of every unlocked house special.
    pub reset_pool: Vec<usize>,
    /// Internal: legacy mode (no draws, no Trick Tax cost, Doping/Resetting not searched).
    pub legacy: bool,
}

impl Default for TurnOptions {
    fn default() -> Self {
        TurnOptions {
            coins: 0,
            gauge: 0,
            hand_limit: 0,
            discard_coin_per_card: 20,
            reset_pool: vec![
                crate::data::T_CHECK,
                crate::data::T_DOUBLE_FIST,
                crate::data::T_COOL_OFF,
            ],
            legacy: false,
        }
    }
}

impl TurnOptions {
    /// Full-model defaults: unlimited coins/gauge 0, hand limit 7, base Reset pool.
    pub fn full() -> Self {
        TurnOptions {
            coins: 0,
            gauge: 0,
            hand_limit: 7,
            discard_coin_per_card: 20,
            reset_pool: Self::default().reset_pool,
            legacy: false,
        }
    }
}
