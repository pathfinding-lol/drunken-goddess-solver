//! Turn the game's live objects into a `StateInput` snapshot.
//!
//! Two layers:
//! 1. `read_snapshot` attaches to the game read-only, resolves the object graph with offsets +
//!    UE5 reflection by property name, and collects a `RawSnapshot` of plain values.
//! 2. `build_state` is pure: it maps raw ids (DrinkID, SkillItemID, rule ids) to the solver's
//!    `StateInput` and explains every gap in the notes. All mapping is unit tested without a game.

use super::process::Process;
use super::ue5::{default_offsets, Offsets, Prop, Ue5};
use super::LiveSnapshot;
use crate::data::GlassKind;
use crate::types::{ChangeInput, PassiveInput, PlayerInput, RulesInput, StateInput};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Id mapping (pure)
// ---------------------------------------------------------------------------

/// Map a game `DrinkID` to the solver's canonical shelf key (glass class).
///
/// 10 Hellmouth, 20 Hellquila, 30 Water, 40 Hellspirytus, 120 Astaquila.
/// House specials: 50 Lucifabsinthe, 60 Belphemead, 70 Asmoretto are 1-ABV (Hellmouth class);
/// 80 Satavodka, 90 Mammotreau, 100 Leviavit, 110 Beelzebourbon are 5-ABV (Hellquila class).
pub fn drink_id_to_key(id: i32) -> Option<&'static str> {
    Some(match id {
        10 => "hellmouth",
        20 => "hellquila",
        30 => "water",
        40 => "hellspirytus",
        50 | 60 | 70 => "hellmouth",
        80 | 90 | 100 | 110 => "hellquila",
        120 => "astaquila",
        _ => return None,
    })
}

/// Canonical key for an unlocked house-special drink (used by the Change shelf odds).
pub fn unlocked_drink_key(id: i32) -> Option<&'static str> {
    Some(match id {
        50 => "lucifabsinthe",
        60 => "belphemead",
        70 => "asmoretto",
        80 => "satavodka",
        90 => "mammotreau",
        100 => "leviavit",
        110 => "beelzebourbon",
        _ => return None,
    })
}

/// Map a hand card `SkillItemID` (1..10) to the solver's trick key.
pub fn skill_id_to_trick(id: i32) -> Option<&'static str> {
    Some(match id {
        1 => "check",
        2 => "doubleFist",
        3 => "coolOff",
        4 => "demonsBlessing",
        5 => "bell",
        6 => "breakthrough",
        7 => "doping",
        8 => "heavenOrHell",
        9 => "pukeyKiss",
        10 => "resettingShot",
        _ => return None,
    })
}

/// Passive in-hand cards: 101..=104 Demon's Liver Lv.1..4 (-1..-4), 201..=204 Bad Buzz (+1..+4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Passive {
    Liver(i32),
    Buzz(i32),
}

pub fn passive_from_skill_id(id: i32) -> Option<Passive> {
    match id {
        101..=104 => Some(Passive::Liver(id - 100)),
        201..=204 => Some(Passive::Buzz(id - 200)),
        _ => None,
    }
}

/// Femme rule ids (fam_ai.json `SkillItemID`). Returns the solver's rule name/tag.
pub fn fam_skill_tag(id: i32) -> Option<&'static str> {
    Some(match id {
        1 => "double",
        2 => "triple",
        3 => "waterChaser",
        4 => "hellspirytus",
        6 => "astaquila",
        8 => "suddenDeath",
        9 => "brainFog",
        11 => "armageddon",
        13 => "demonsDecree",
        14 => "lastCall",
        17 => "femmesBlessing",
        19 => "trickTax",
        _ => return None,
    })
}

/// Display name of any Femme rule id (including ones the turn solver does not model directly).
pub fn fam_skill_name(id: i32) -> &'static str {
    match id {
        1 => "Double",
        2 => "Triple",
        3 => "Water Chaser",
        4 => "Hellspirytus",
        5 => "Inferno Seven",
        6 => "Astaquila",
        7 => "Chaos Trick",
        8 => "Sudden Death",
        9 => "Brain Fog",
        10 => "(unknown rule 10)",
        11 => "Armageddon",
        12 => "Limit",
        13 => "Demon's Decree",
        14 => "Last Call",
        15 => "Hangover",
        16 => "Blind Shuffle",
        17 => "Femme's Blessing",
        18 => "Prohibition",
        19 => "Trick Tax",
        _ => "(unknown rule)",
    }
}

/// Reroll base cost from the story level (1..4: 10/20/30/40, Challenge level 5: 50).
pub fn reroll_base_for_level(story_level: i32) -> i32 {
    match story_level {
        1 => 10,
        2 => 20,
        3 => 30,
        4 => 40,
        _ => 50,
    }
}

// ---------------------------------------------------------------------------
// Raw snapshot (plain values read from the game; serialisable for debugging)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawGlass {
    pub drink_id: Option<i32>,
    #[serde(default)]
    pub opened: bool,
    #[serde(default)]
    pub selected: bool,
    #[serde(default)]
    pub multiplier: Option<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawCard {
    pub skill_id: i32,
    #[serde(default)]
    pub sealed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawSnapshot {
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub in_match: bool,
    #[serde(default)]
    pub you_alcohol: Option<i32>,
    #[serde(default)]
    pub you_max: Option<i32>,
    #[serde(default)]
    pub femme_alcohol: Option<i32>,
    #[serde(default)]
    pub femme_max: Option<i32>,
    #[serde(default)]
    pub glasses: Vec<RawGlass>,
    #[serde(default)]
    pub deck: Vec<i32>,
    #[serde(default)]
    pub hand: Vec<RawCard>,
    #[serde(default)]
    pub fam_skills: Vec<i32>,
    #[serde(default)]
    pub unlocked: Vec<i32>,
    #[serde(default)]
    pub coins: Option<i32>,
    #[serde(default)]
    pub story_level: Option<i32>,
    #[serde(default)]
    pub player_level: Option<i32>,
    #[serde(default)]
    pub current_turn: Option<i32>,
    #[serde(default)]
    pub fam_rule_gauge: Option<i32>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// Pure mapping from raw values to the solver state. Every gap becomes a note.
pub fn build_state(raw: &RawSnapshot) -> (Option<StateInput>, Vec<String>) {
    let mut notes: Vec<String> = raw.notes.clone();
    if !raw.in_match {
        notes.push("No drinking match is active (MainGameDirector is null): start or resume a round.".into());
        return (None, notes);
    }

    // ---- shelf / revealed -------------------------------------------------
    let mut shelf: Vec<String> = Vec::new();
    let mut revealed: [Option<String>; 3] = [None, None, None];
    let have_glasses = raw.glasses.len() == 3 && raw.glasses.iter().all(|g| g.drink_id.is_some());
    if have_glasses {
        for g in &raw.glasses {
            let id = g.drink_id.unwrap();
            match drink_id_to_key(id) {
                Some(k) => shelf.push(k.to_string()),
                None => {
                    notes.push(format!("unknown DrinksID {id} on a glass; cannot build the state"));
                    return (None, notes);
                }
            }
        }
        let opened = raw.glasses.iter().filter(|g| g.opened).count();
        if opened == 3 {
            for i in 0..3 {
                revealed[i] = Some(shelf[i].clone());
            }
            notes.push("All three glasses are opened in-game: revealed positions were filled from the glass array (order does not matter when all three are known).".into());
        } else if opened > 0 {
            notes.push(format!(
                "{opened} of 3 glasses are revealed in-game, but the external reader cannot map the glass array to Left/Center/Right; revealed positions were left empty. Set the known glass in the UI if it matters."
            ));
        }
        for (i, g) in raw.glasses.iter().enumerate() {
            if let Some(m) = g.multiplier {
                if (m - 1.0).abs() > 0.01 {
                    notes.push(format!(
                        "glass {i} has a per-glass multiplier of {m:.2} (Demon's Blessing); the solver state has no multiplier field, so results may be off."
                    ));
                }
            }
        }
    } else if raw.deck.len() == 3 {
        for id in &raw.deck {
            match drink_id_to_key(*id) {
                Some(k) => shelf.push(k.to_string()),
                None => {
                    notes.push(format!("unknown DrinkID {id} in DrinkDeck; cannot build the state"));
                    return (None, notes);
                }
            }
        }
        notes.push("Shelf read from DrinkDeck (the glasses are not poured yet).".into());
    } else {
        notes.push(format!(
            "No complete shelf yet ({} glass(es) on the board, DrinkDeck has {} drink(s)).",
            raw.glasses.len(),
            raw.deck.len()
        ));
        return (None, notes);
    }
    if shelf.len() != 3 {
        notes.push("Shelf does not hold three drinks.".into());
        return (None, notes);
    }

    // ---- players ----------------------------------------------------------
    let (Some(ya), Some(ym), Some(fa), Some(fm)) =
        (raw.you_alcohol, raw.you_max, raw.femme_alcohol, raw.femme_max)
    else {
        notes.push("Could not read both players' current and max alcohol.".into());
        return (None, notes);
    };

    // ---- hand / passive ---------------------------------------------------
    let mut hand: BTreeMap<String, u32> = BTreeMap::new();
    let mut liver = 0i32;
    let mut buzz = 0i32;
    let mut sealed_count = 0u32;
    let mut unknown_ids: BTreeSet<i32> = BTreeSet::new();
    for c in &raw.hand {
        if let Some(t) = skill_id_to_trick(c.skill_id) {
            if c.sealed {
                sealed_count += 1;
            } else {
                *hand.entry(t.to_string()).or_insert(0) += 1;
            }
        } else if let Some(Passive::Liver(l)) = passive_from_skill_id(c.skill_id) {
            liver += l;
        } else if let Some(Passive::Buzz(b)) = passive_from_skill_id(c.skill_id) {
            buzz += b;
        } else {
            unknown_ids.insert(c.skill_id);
        }
    }
    if sealed_count > 0 {
        notes.push(format!(
            "{sealed_count} sealed card(s) in hand were left out of the solver hand (Limit / Prohibition)."
        ));
    }
    if !unknown_ids.is_empty() {
        notes.push(format!("unknown hand card id(s) ignored: {unknown_ids:?}"));
    }

    // ---- rules ------------------------------------------------------------
    let mut rules = RulesInput::default();
    let mut unmodeled: Vec<String> = Vec::new();
    for id in &raw.fam_skills {
        match fam_skill_tag(*id) {
            Some("double") => rules.double = true,
            Some("triple") => rules.triple = true,
            Some("waterChaser") => rules.water_chaser = true,
            Some("hellspirytus") => rules.hellspirytus = true,
            Some("astaquila") => rules.astaquila = true,
            Some("suddenDeath") => rules.sudden_death = true,
            Some("brainFog") => rules.brain_fog = true,
            Some("armageddon") => rules.armageddon = true,
            Some("demonsDecree") => rules.demons_decree = true,
            Some("lastCall") => rules.last_call = true,
            Some("femmesBlessing") => rules.femmes_blessing = true,
            Some("trickTax") => rules.trick_tax = true,
            Some(_) => {}
            None => unmodeled.push(fam_skill_name(*id).to_string()),
        }
    }
    if !unmodeled.is_empty() {
        notes.push(format!(
            "Active rule(s) not directly modeled by the turn solver: {}. Your hand and sealed cards already show their effect; shelf rules are included in the Change odds.",
            unmodeled.join(", ")
        ));
    }

    // ---- unlocked specials ------------------------------------------------
    let mut unlocked: Vec<String> = Vec::new();
    for id in &raw.unlocked {
        if let Some(k) = unlocked_drink_key(*id) {
            unlocked.push(k.to_string());
        }
    }

    // ---- Change estimate --------------------------------------------------
    let has_rules = !raw.fam_skills.is_empty();
    let free = 1 + i32::from(has_rules);
    let base = reroll_base_for_level(raw.story_level.unwrap_or(1));
    let coins = raw.coins.unwrap_or(0);
    notes.push(format!(
        "Change costs are estimated: {free} free Change(s) this turn (1 base + 1 for an active rule; soul bonuses not read), no paid Changes yet, base cost {base}. Adjust in the UI if your run differs."
    ));
    notes.push(
        "Card levels (SkillItemRanks) are not parsed: cards are solved at Lv.1 unless you set their levels in the UI."
            .to_string(),
    );

    let state = StateInput {
        you: PlayerInput { alcohol: ya, max: ym },
        femme: PlayerInput { alcohol: fa, max: fm },
        shelf,
        revealed,
        hand,
        ranks: BTreeMap::new(),
        passive: PassiveInput { liver, buzz },
        rules,
        unlocked,
        change: Some(ChangeInput { free, paid: 0, base, coins, include: true }),
        run: None,
    };
    (Some(state), notes)
}

// ---------------------------------------------------------------------------
// Process-level reading
// ---------------------------------------------------------------------------

pub fn find_game_pid() -> Option<u32> {
    Process::find_game_pid()
}

fn hex_json(v: Option<u64>) -> Value {
    match v {
        Some(x) => json!(format!("0x{x:X}")),
        None => Value::Null,
    }
}

fn read_i32_prop(ue: &Ue5, obj: u64, props: &HashMap<String, Prop>, name: &str) -> Option<i32> {
    let p = props.get(name)?;
    ue.proc.read_i32(obj + p.offset)
}

fn read_u64_prop(ue: &Ue5, obj: u64, props: &HashMap<String, Prop>, name: &str) -> Option<u64> {
    let p = props.get(name)?;
    let v = ue.proc.read_u64(obj + p.offset)?;
    Process::sane_ptr(v).then_some(v)
}

fn read_bool_prop(ue: &Ue5, obj: u64, props: &HashMap<String, Prop>, name: &str) -> Option<bool> {
    let p = props.get(name)?;
    Some(ue.proc.read_u8(obj + p.offset)? != 0)
}

fn read_asset_int(ue: &Ue5, asset: u64, prop_name: &str) -> Option<i32> {
    if !Process::sane_ptr(asset) {
        return None;
    }
    let props = ue.object_props(asset)?;
    read_i32_prop(ue, asset, &props, prop_name)
}

/// Read (current, max) alcohol for one fighter.
///
/// Preferred path: `main.<Player|Bartender>` -> `DrinkerStatus` -> reflected `AlcoholCurrent` /
/// `AlcoholMax`. Fallbacks (fixed offsets from the Ver.1.0.2 offsets table): fighter at
/// `main + playerFighterOff/femmeFighterOff`, component at `fighter + intoxCompOff`, values at
/// `+0x124` / `+0x12C`. The component class is always verified by name.
fn read_intox(
    ue: &Ue5,
    main: u64,
    main_props: &Option<Rc<HashMap<String, Prop>>>,
    is_femme: bool,
    notes: &mut Vec<String>,
) -> (Option<i32>, Option<i32>) {
    let side = if is_femme { "Femme" } else { "You" };
    let fighter_prop = if is_femme { "Bartender" } else { "Player" };

    let mut fighter: Option<u64> = None;
    let mut used_fixed_fighter = false;
    if let Some(props) = main_props {
        fighter = read_u64_prop(ue, main, props, fighter_prop);
    }
    if fighter.is_none() {
        let off = if is_femme { ue.offsets.femme_fighter_off } else { ue.offsets.player_fighter_off };
        fighter = ue.proc.read_u64(main + off).filter(|v| Process::sane_ptr(*v));
        used_fixed_fighter = true;
    }
    let Some(fighter) = fighter else {
        notes.push(format!("{side}: fighter object pointer could not be read."));
        return (None, None);
    };
    if used_fixed_fighter {
        notes.push(format!(
            "{side}: fighter pointer read with the fixed offset (reflection did not resolve '{fighter_prop}')."
        ));
    }

    let mut comp: Option<u64> = None;
    let mut used_fixed_comp = false;
    if let Some(fprops) = ue.object_props(fighter) {
        if let Some(p) = fprops.get("DrinkerStatus") {
            let v = ue.proc.read_u64(fighter + p.offset).unwrap_or(0);
            if Process::sane_ptr(v) {
                comp = Some(v);
            }
        }
    }
    if comp.is_none() {
        comp = ue
            .proc
            .read_u64(fighter + ue.offsets.intox_comp_off)
            .filter(|v| Process::sane_ptr(*v));
        used_fixed_comp = true;
    }
    let Some(comp) = comp else {
        notes.push(format!("{side}: DrinkerStatus component pointer could not be read."));
        return (None, None);
    };
    let cname = ue.class_name_of(comp).unwrap_or_default();
    if cname != "BCS_DrinkerStatusComponent" {
        notes.push(format!(
            "{side}: DrinkerStatus pointer has class '{cname}', expected BCS_DrinkerStatusComponent; skipping to avoid garbage values."
        ));
        return (None, None);
    }
    if used_fixed_comp {
        notes.push(format!(
            "{side}: DrinkerStatus pointer read with the fixed offset 0x{:X} (reflection did not resolve 'DrinkerStatus').",
            ue.offsets.intox_comp_off
        ));
    }

    let mut cur: Option<i32> = None;
    let mut mx: Option<i32> = None;
    if let Some(cprops) = ue.object_props(comp) {
        cur = read_i32_prop(ue, comp, &cprops, "AlcoholCurrent");
        mx = read_i32_prop(ue, comp, &cprops, "AlcoholMax");
    }
    if cur.is_none() {
        cur = ue.proc.read_i32(comp + 0x124);
    }
    if mx.is_none() {
        mx = ue.proc.read_i32(comp + 0x12C);
    }
    (cur, mx)
}

fn read_drink_deck(
    ue: &Ue5,
    main: u64,
    main_props: &Option<Rc<HashMap<String, Prop>>>,
    notes: &mut Vec<String>,
) -> Vec<i32> {
    let mut out = Vec::new();
    let Some(props) = main_props else { return out };
    let Some(p) = props.get("DrinkDeck") else {
        return out;
    };
    let Some(ptrs) = ue.read_tarray_ptrs(main + p.offset) else {
        notes.push("DrinkDeck TArray is unreadable or has an unexpected shape.".into());
        return out;
    };
    for ptr in ptrs {
        if let Some(id) = read_asset_int(ue, ptr, "DrinkID") {
            if id > 0 {
                out.push(id);
            }
        }
    }
    out
}

fn read_glasses(
    ue: &Ue5,
    main: u64,
    main_props: &Option<Rc<HashMap<String, Prop>>>,
    notes: &mut Vec<String>,
) -> Vec<RawGlass> {
    let mut out = Vec::new();
    let Some(props) = main_props else { return out };
    let Some(hp) = props.get("GlassPlacementHandler") else {
        return out;
    };
    let handler = ue.proc.read_u64(main + hp.offset).unwrap_or(0);
    if !Process::sane_ptr(handler) {
        return out;
    }
    let Some(hprops) = ue.object_props(handler) else {
        notes.push("GlassPlacementHandler has no readable class properties.".into());
        return out;
    };
    let Some(gp) = hprops.get("GlassesOnBoard") else {
        notes.push("GlassPlacementHandler.GlassesOnBoard was not found by reflection.".into());
        return out;
    };
    let Some(ptrs) = ue.read_tarray_ptrs(handler + gp.offset) else {
        notes.push("GlassesOnBoard TArray is unreadable or has an unexpected shape.".into());
        return out;
    };
    for g in ptrs.into_iter().filter(|p| Process::sane_ptr(*p)) {
        let mut rg = RawGlass::default();
        if let Some(gprops) = ue.object_props(g) {
            if let Some(dp) = gprops.get("DrinkData") {
                let asset = ue.proc.read_u64(g + dp.offset).unwrap_or(0);
                rg.drink_id = read_asset_int(ue, asset, "DrinkID");
            }
            rg.opened = read_bool_prop(ue, g, &gprops, "bIsOpenedToPlayer").unwrap_or(false);
            if let Some(sp) = gprops.get("SelectedBy") {
                let sel = ue.proc.read_u64(g + sp.offset).unwrap_or(0);
                rg.selected = Process::sane_ptr(sel);
            }
            if let Some(ep) = gprops.get("EffectToDrink") {
                // StructProperty: Multiplier inside the inline struct (struct_ptr holds its type).
                if ep.struct_ptr != 0 {
                    let sprops = ue.props_of_struct(ep.struct_ptr);
                    if let Some(mp) = sprops.get("Multiplier") {
                        rg.multiplier = ue.proc.read_f32(g + ep.offset + mp.offset);
                    }
                }
                if rg.multiplier.is_none() {
                    // Fallback: the effect might be a pointer to a struct/object.
                    let eff_obj = ue.proc.read_u64(g + ep.offset).unwrap_or(0);
                    if Process::sane_ptr(eff_obj) {
                        if let Some(eprops) = ue.object_props(eff_obj) {
                            if let Some(mp) = eprops.get("Multiplier") {
                                rg.multiplier = ue.proc.read_f32(eff_obj + mp.offset);
                            }
                        }
                    }
                }
            }
        }
        out.push(rg);
    }
    out
}

fn read_hand(
    ue: &Ue5,
    prog: u64,
    prog_props: &Rc<HashMap<String, Prop>>,
    notes: &mut Vec<String>,
) -> Vec<RawCard> {
    let mut out = Vec::new();
    let Some(p) = prog_props.get("CurrentSkillItems") else {
        notes.push("PlayerProgress.CurrentSkillItems was not found by reflection; hand left empty.".into());
        return out;
    };
    let Some(ptrs) = ue.read_tarray_ptrs(prog + p.offset) else {
        notes.push("CurrentSkillItems TArray is unreadable; hand left empty.".into());
        return out;
    };
    for ptr in ptrs {
        if ptr == 0 {
            continue;
        }
        let Some(cprops) = ue.object_props(ptr) else {
            notes.push("A hand card object has no readable class properties.".into());
            continue;
        };
        let Some(skill_id) = read_i32_prop(ue, ptr, &cprops, "SkillItemID") else {
            notes.push("A hand card has no readable SkillItemID.".into());
            continue;
        };
        let sealed = read_bool_prop(ue, ptr, &cprops, "bIsSealed").unwrap_or(false);
        out.push(RawCard { skill_id, sealed });
    }
    out
}

/// Attach, read, map. Never panics: every failure becomes a note and a partial snapshot.
pub fn read_snapshot(pid_override: Option<u32>) -> LiveSnapshot {
    let pid = pid_override.or_else(Process::find_game_pid);
    let Some(pid) = pid else {
        return LiveSnapshot {
            ok: false,
            attached: false,
            pid: None,
            phase: Some("NotRunning".into()),
            state: None,
            notes: vec![format!(
                "Drunken Goddess Reflux is not running ({GAME_EXE_HINT} was not found). Start the game, then read again."
            )],
            raw: json!({}),
        };
    };

    let proc = match Process::attach(pid) {
        Ok(p) => p,
        Err(e) => {
            return LiveSnapshot {
                ok: false,
                attached: false,
                pid: Some(pid),
                phase: None,
                state: None,
                notes: vec![e],
                raw: json!({}),
            };
        }
    };

    let mut notes: Vec<String> = Vec::new();
    let offsets: Offsets = default_offsets();
    let mut ue = Ue5::new(&proc, offsets);

    let mut fname_ok = ue.verify_fname_pool();
    let mut discovered: Option<u64> = None;
    if !fname_ok {
        notes.push("FNamePool at the configured RVA did not verify; scanning nearby memory...".into());
        if ue.discover_fname_pool() {
            fname_ok = true;
            discovered = Some(ue.offsets.rva_fname_pool);
            notes.push(format!("FNamePool found by scan at RVA 0x{:X}.", ue.offsets.rva_fname_pool));
        }
    }

    let mut raw = RawSnapshot::default();
    let mut diag = serde_json::Map::new();
    diag.insert("pid".into(), json!(pid));
    diag.insert("module_base".into(), hex_json(Some(proc.module_base())));
    diag.insert("module_size".into(), json!(proc.module_size()));
    diag.insert("offsets".into(), ue.offsets.to_json());
    diag.insert("fname_pool_ok".into(), json!(fname_ok));
    diag.insert("fname_pool_discovered_at".into(), hex_json(discovered));

    let finish = |ue: &Ue5, raw: &RawSnapshot, notes: Vec<String>, diag: serde_json::Map<String, Value>| {
        let (state, mut all_notes) = build_state(raw);
        // build_state copies raw.notes itself, so only append the reader notes once.
        let mut combined = notes;
        for n in all_notes.drain(..) {
            if !raw.notes.contains(&n) {
                combined.push(n);
            }
        }
        let mut d = diag;
        d.insert("raw".into(), serde_json::to_value(raw).unwrap_or(Value::Null));
        d.insert("ue5".into(), json!(ue.stats.borrow().clone()));
        LiveSnapshot {
            ok: true,
            attached: true,
            pid: Some(pid),
            phase: Some(raw.phase.clone()),
            state,
            notes: combined,
            raw: Value::Object(d),
        }
    };

    if !fname_ok {
        notes.push(
            "FNamePool not found: offsets do not match this game build (or the game is still starting). Reflection is unavailable."
                .into(),
        );
        raw.phase = "NotInMatch".into();
        return finish(&ue, &raw, notes, diag);
    }

    // ---- world and subsystems ---------------------------------------------
    let world = ue.world_ptr();
    diag.insert("world".into(), hex_json(world));
    let Some(world) = world else {
        notes.push(
            "Could not read UWorld* at rvaMatchManager; the offsets do not match this game build or the game is still loading."
                .into(),
        );
        raw.phase = "NotInMatch".into();
        return finish(&ue, &raw, notes, diag);
    };
    let main = ue.find_world_subsystem(world, "BCS_MainGameSubsystem");
    let prog = ue
        .find_world_subsystem(world, "BCS_PlayerProgressSubsystem")
        .or_else(|| ue.run_state_ptr());
    diag.insert("main_subsystem".into(), hex_json(main));
    diag.insert("progress_subsystem".into(), hex_json(prog));

    let Some(main) = main else {
        notes.push(
            "BCS_MainGameSubsystem not found in the world subsystem map (main menu, loading screen, or shifted offsets)."
                .into(),
        );
        raw.phase = "NotInMatch".into();
        return finish(&ue, &raw, notes, diag);
    };
    let main_props = ue.object_props(main);

    // ---- active match flag (MainGameDirector) -----------------------------
    let mut director: Option<u64> = None;
    if let Some(props) = &main_props {
        director = read_u64_prop(&ue, main, props, "MainGameDirector");
    }
    if director.is_none() {
        let v = ue.proc.read_u64(main + 0xA8).unwrap_or(0);
        if Process::sane_ptr(v) {
            director = Some(v);
        }
    }
    raw.in_match = director.is_some();

    // ---- fields readable even outside a match -----------------------------
    if let Some(props) = &main_props {
        raw.current_turn = read_i32_prop(&ue, main, props, "CurrentTurn");
        raw.fam_rule_gauge = read_i32_prop(&ue, main, props, "FamRuleGauge");
    }

    // ---- progress subsystem (coins, level, hand, unlocked drinks) ---------
    let mut prog_props_opt: Option<Rc<HashMap<String, Prop>>> = None;
    if let Some(prog) = prog {
        if let Some(pprops) = ue.object_props(prog) {
            raw.coins = read_i32_prop(&ue, prog, &pprops, "CurrentCoins");
            raw.story_level = read_i32_prop(&ue, prog, &pprops, "CurrentGameLevel");
            raw.player_level = read_i32_prop(&ue, prog, &pprops, "CurrentPlayerLevel");
            if raw.in_match {
                raw.hand = read_hand(&ue, prog, &pprops, &mut notes);
            }
            if let Some(up) = pprops.get("UnlockedDrinks") {
                if let Some(ptrs) = ue.read_tarray_ptrs(prog + up.offset) {
                    for ptr in ptrs {
                        if let Some(id) = read_asset_int(&ue, ptr, "DrinkID") {
                            if id > 0 {
                                raw.unlocked.push(id);
                            }
                        }
                    }
                } else {
                    notes.push("UnlockedDrinks TArray is unreadable; Change odds assume no house specials.".into());
                }
            } else {
                notes.push("PlayerProgress.UnlockedDrinks was not found by reflection; Change odds assume no house specials.".into());
            }
            prog_props_opt = Some(pprops);
        }
    } else {
        notes.push("BCS_PlayerProgressSubsystem not found; hand, coins, level and unlocked drinks are unavailable.".into());
    }
    let _ = prog_props_opt;
    if raw.coins.is_none() {
        if let Some(prog) = prog {
            // Verified fixed offset fallback (offsets table: saveMirrorOff is unrelated; 0x238 is CurrentCoins).
            raw.coins = ue.proc.read_i32(prog + 0x238);
            if raw.coins.is_some() {
                notes.push("Coins read with the fixed offset 0x238 (reflection did not resolve 'CurrentCoins').".into());
            }
        }
    }
    if raw.story_level.is_none() {
        if let Some(prog) = prog {
            raw.story_level = ue.proc.read_i32(prog + 0x19C);
            if raw.story_level.is_some() {
                notes.push("Story level read with the fixed offset 0x19C (reflection did not resolve 'CurrentGameLevel').".into());
            }
        }
    }

    if !raw.in_match {
        raw.phase = "NotInMatch".into();
        return finish(&ue, &raw, notes, diag);
    }

    // ---- match fields -----------------------------------------------------
    let (you_cur, you_max) = read_intox(&ue, main, &main_props, false, &mut notes);
    let (femme_cur, femme_max) = read_intox(&ue, main, &main_props, true, &mut notes);
    raw.you_alcohol = you_cur;
    raw.you_max = you_max;
    raw.femme_alcohol = femme_cur;
    raw.femme_max = femme_max;

    raw.glasses = read_glasses(&ue, main, &main_props, &mut notes);
    raw.deck = read_drink_deck(&ue, main, &main_props, &mut notes);

    if let Some(props) = &main_props {
        if let Some(fp) = props.get("CurrentFamSkills") {
            match ue.read_tarray_ptrs(main + fp.offset) {
                Some(ptrs) => {
                    for ptr in ptrs {
                        if ptr == 0 {
                            continue;
                        }
                        if let Some(id) = read_asset_int(&ue, ptr, "SkillItemID") {
                            if id > 0 {
                                raw.fam_skills.push(id);
                            }
                        }
                    }
                }
                None => notes.push("CurrentFamSkills TArray is unreadable; active rules were not detected.".into()),
            }
        } else {
            notes.push("MainGameSubsystem.CurrentFamSkills was not found by reflection; active rules were not detected.".into());
        }
    }

    raw.phase = if raw.glasses.iter().any(|g| g.selected) {
        "SelectGlass".into()
    } else if raw.glasses.len() == 3 {
        "TrickPhase".into()
    } else if raw.deck.len() == 3 {
        "BoardReroll".into()
    } else {
        "InMatch".into()
    };

    finish(&ue, &raw, notes, diag)
}

const GAME_EXE_HINT: &str = "PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe";

/// True when `key` is a canonical drink key the reader can emit for a glass (helper for tests).
pub fn is_canonical_glass_key(key: &str) -> bool {
    GlassKind::from_drink_key(key).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drink_ids_map_to_classes() {
        assert_eq!(drink_id_to_key(10), Some("hellmouth"));
        assert_eq!(drink_id_to_key(20), Some("hellquila"));
        assert_eq!(drink_id_to_key(30), Some("water"));
        assert_eq!(drink_id_to_key(40), Some("hellspirytus"));
        assert_eq!(drink_id_to_key(120), Some("astaquila"));
        for id in [50, 60, 70] {
            assert_eq!(drink_id_to_key(id), Some("hellmouth"));
        }
        for id in [80, 90, 100, 110] {
            assert_eq!(drink_id_to_key(id), Some("hellquila"));
        }
        assert_eq!(drink_id_to_key(999), None);
    }

    #[test]
    fn skill_ids_map_to_tricks_and_passives() {
        let names: Vec<_> = (1..=10).map(|i| skill_id_to_trick(i).unwrap()).collect();
        assert_eq!(
            names,
            vec![
                "check",
                "doubleFist",
                "coolOff",
                "demonsBlessing",
                "bell",
                "breakthrough",
                "doping",
                "heavenOrHell",
                "pukeyKiss",
                "resettingShot"
            ]
        );
        assert_eq!(skill_id_to_trick(11), None);
        assert_eq!(passive_from_skill_id(101), Some(Passive::Liver(1)));
        assert_eq!(passive_from_skill_id(104), Some(Passive::Liver(4)));
        assert_eq!(passive_from_skill_id(201), Some(Passive::Buzz(1)));
        assert_eq!(passive_from_skill_id(204), Some(Passive::Buzz(4)));
        assert_eq!(passive_from_skill_id(105), None);
        assert_eq!(passive_from_skill_id(0), None);
    }

    #[test]
    fn rule_ids_and_reroll_base() {
        assert_eq!(fam_skill_tag(1), Some("double"));
        assert_eq!(fam_skill_tag(2), Some("triple"));
        assert_eq!(fam_skill_tag(4), Some("hellspirytus"));
        assert_eq!(fam_skill_tag(6), Some("astaquila"));
        assert_eq!(fam_skill_tag(13), Some("demonsDecree"));
        assert_eq!(fam_skill_tag(17), Some("femmesBlessing"));
        assert_eq!(fam_skill_tag(19), Some("trickTax"));
        // 7 Chaos Trick, 12 Limit, 15 Hangover, 18 Prohibition are real but not solver fields.
        for id in [7, 12, 15, 18] {
            assert_eq!(fam_skill_tag(id), None);
            assert_ne!(fam_skill_name(id), "(unknown rule)");
        }
        assert_eq!(reroll_base_for_level(1), 10);
        assert_eq!(reroll_base_for_level(2), 20);
        assert_eq!(reroll_base_for_level(3), 30);
        assert_eq!(reroll_base_for_level(4), 40);
        assert_eq!(reroll_base_for_level(5), 50);
    }

    fn sample_raw() -> RawSnapshot {
        RawSnapshot {
            phase: "TrickPhase".into(),
            in_match: true,
            you_alcohol: Some(19),
            you_max: Some(23),
            femme_alcohol: Some(41),
            femme_max: Some(45),
            glasses: vec![
                RawGlass { drink_id: Some(20), opened: false, selected: false, multiplier: Some(1.0) },
                RawGlass { drink_id: Some(10), opened: false, selected: false, multiplier: Some(1.0) },
                RawGlass { drink_id: Some(10), opened: false, selected: false, multiplier: Some(1.0) },
            ],
            hand: vec![RawCard { skill_id: 1, sealed: false }],
            fam_skills: vec![1, 13],
            unlocked: vec![50, 80],
            coins: Some(120),
            story_level: Some(2),
            ..RawSnapshot::default()
        }
    }

    #[test]
    fn build_state_maps_glasses_hand_rules_and_change() {
        let raw = sample_raw();
        let (state, notes) = build_state(&raw);
        let st = state.expect("state built");
        assert_eq!(st.shelf, vec!["hellquila", "hellmouth", "hellmouth"]);
        assert_eq!(st.revealed, [None, None, None]);
        assert_eq!(st.you.alcohol, 19);
        assert_eq!(st.femme.max, 45);
        assert_eq!(st.hand.get("check"), Some(&1));
        assert!(st.rules.double && st.rules.demons_decree && !st.rules.triple);
        assert_eq!(st.unlocked, vec!["lucifabsinthe", "satavodka"]);
        let ch = st.change.as_ref().unwrap();
        assert_eq!(ch.free, 2, "1 base + 1 for an active rule");
        assert_eq!(ch.base, 20);
        assert_eq!(ch.coins, 120);
        assert!(notes.iter().any(|n| n.contains("estimated")));
        assert!(notes.iter().any(|n| n.contains("SkillItemRanks")));
    }

    #[test]
    fn build_state_revealed_only_when_all_three_opened() {
        let mut raw = sample_raw();
        raw.glasses[0].opened = true;
        let (state, notes) = build_state(&raw);
        let st = state.unwrap();
        assert_eq!(st.revealed, [None, None, None]);
        assert!(notes.iter().any(|n| n.contains("cannot map")));

        for g in raw.glasses.iter_mut() {
            g.opened = true;
        }
        let (state, _) = build_state(&raw);
        let st = state.unwrap();
        assert_eq!(
            st.revealed,
            [Some("hellquila".into()), Some("hellmouth".into()), Some("hellmouth".into())]
        );
    }

    #[test]
    fn build_state_uses_deck_when_glasses_not_poured() {
        let mut raw = sample_raw();
        raw.glasses.clear();
        raw.deck = vec![10, 20, 20];
        let (state, notes) = build_state(&raw);
        let st = state.unwrap();
        assert_eq!(st.shelf, vec!["hellmouth", "hellquila", "hellquila"]);
        assert_eq!(st.revealed, [None, None, None]);
        assert!(notes.iter().any(|n| n.contains("DrinkDeck")));
    }

    #[test]
    fn build_state_handles_passives_sealed_unmodeled_rules_and_not_in_match() {
        let mut raw = sample_raw();
        raw.hand = vec![
            RawCard { skill_id: 1, sealed: false },
            RawCard { skill_id: 3, sealed: true },
            RawCard { skill_id: 101, sealed: false },
            RawCard { skill_id: 104, sealed: false },
            RawCard { skill_id: 201, sealed: false },
            RawCard { skill_id: 999, sealed: false },
        ];
        raw.fam_skills.push(15); // Hangover (not modeled)
        let (state, notes) = build_state(&raw);
        let st = state.unwrap();
        assert_eq!(st.hand.get("check"), Some(&1));
        assert_eq!(st.hand.get("coolOff"), None);
        assert_eq!(st.passive.liver, 5);
        assert_eq!(st.passive.buzz, 1);
        assert!(notes.iter().any(|n| n.contains("sealed card")));
        assert!(notes.iter().any(|n| n.contains("Hangover")));
        assert!(notes.iter().any(|n| n.contains("999")));

        let mut idle = sample_raw();
        idle.in_match = false;
        let (state, notes) = build_state(&idle);
        assert!(state.is_none());
        assert!(notes.iter().any(|n| n.contains("No drinking match")));
    }

    #[test]
    fn build_state_reports_incomplete_data_instead_of_guessing() {
        let mut raw = sample_raw();
        raw.femme_max = None;
        let (state, notes) = build_state(&raw);
        assert!(state.is_none());
        assert!(notes.iter().any(|n| n.contains("max alcohol")));

        let mut raw2 = sample_raw();
        raw2.glasses[1].drink_id = Some(4242);
        let (state, notes) = build_state(&raw2);
        assert!(state.is_none());
        assert!(notes.iter().any(|n| n.contains("4242")));

        let mut raw3 = sample_raw();
        raw3.glasses[0].multiplier = Some(3.0);
        let (state, notes) = build_state(&raw3);
        assert!(state.is_some());
        assert!(notes.iter().any(|n| n.contains("multiplier")));
    }
}
