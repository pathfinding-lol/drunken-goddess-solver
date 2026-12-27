//! Live-reader tests that do not need the game running.
//!
//! The mapping layer is pure and fully tested. The Win32 attach path is exercised only through
//! the graceful-failure cases (no game process, bogus pid); a real object-graph read must be
//! checked with the game open (see docs/LIVE_READING.md, checklist).

use reflux_solver::live::process::Process;
use reflux_solver::live::state::{
    build_state, drink_id_to_key, fam_skill_name, fam_skill_tag, passive_from_skill_id,
    reroll_base_for_level, skill_id_to_trick, unlocked_drink_key, Passive, RawCard, RawGlass,
    RawSnapshot,
};
use reflux_solver::live::ue5::{fname_slot, default_offsets, parse_hex, Offsets};
use reflux_solver::live::{find_game_pid, read_snapshot};

#[test]
fn offsets_embed_matches_installed_build() {
    let o = default_offsets();
    assert_eq!(o.game_build, "27430232");
    assert_eq!(o.schema_version, "1.0.2");
    assert_eq!(o.rva_match_manager, 0x899E630);
    assert_eq!(o.rva_run_manager, 0x89A1348);
    assert_eq!(o.rva_fname_pool, 0x884DB10);
    assert_eq!(o.match_off1, 0x9F0);
    assert_eq!(o.match_off2, 0x398);
    assert_eq!(o.player_fighter_off, 0xB0);
    assert_eq!(o.femme_fighter_off, 0xB8);
    assert_eq!(o.intox_comp_off, 0x340);
    // round-trip through JSON
    let json = o.to_json().to_string();
    let parsed = Offsets::from_json_str(&json).expect("offsets JSON round trip");
    assert_eq!(parsed.rva_fname_pool, o.rva_fname_pool);
    assert_eq!(parse_hex("0x10").unwrap(), 16);
    assert_eq!(parse_hex("10").unwrap(), 16);
    assert!(parse_hex("0xZZ").is_err());
}

#[test]
fn fname_index_arithmetic() {
    assert_eq!(fname_slot(0), (0, 0));
    assert_eq!(fname_slot(0x0001_2345), (1, 0x2345 * 2));
    assert_eq!(fname_slot(0xFFFF_FFFF & 0x0010_0020), (0x10, 0x20 * 2));
}

#[test]
fn lookup_tables_cover_the_whole_cast() {
    // Drinks: base, transform-only, all seven house specials (mapped to 1 or 5 ABV classes).
    for id in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120] {
        assert!(drink_id_to_key(id).is_some(), "drink id {id}");
    }
    assert_eq!(drink_id_to_key(10), Some("hellmouth"));
    assert_eq!(drink_id_to_key(20), Some("hellquila"));
    assert_eq!(drink_id_to_key(30), Some("water"));
    assert_eq!(drink_id_to_key(40), Some("hellspirytus"));
    assert_eq!(drink_id_to_key(120), Some("astaquila"));
    assert_eq!(drink_id_to_key(0), None);
    assert_eq!(drink_id_to_key(121), None);

    // Unlocked list uses the special's own name so the Change odds count the right tier.
    assert_eq!(unlocked_drink_key(50), Some("lucifabsinthe"));
    assert_eq!(unlocked_drink_key(60), Some("belphemead"));
    assert_eq!(unlocked_drink_key(70), Some("asmoretto"));
    assert_eq!(unlocked_drink_key(80), Some("satavodka"));
    assert_eq!(unlocked_drink_key(90), Some("mammotreau"));
    assert_eq!(unlocked_drink_key(100), Some("leviavit"));
    assert_eq!(unlocked_drink_key(110), Some("beelzebourbon"));
    assert_eq!(unlocked_drink_key(10), None);

    // Every solver trick key round-trips through data::trick_index.
    for id in 1..=10 {
        let key = skill_id_to_trick(id).unwrap();
        assert!(reflux_solver::data::trick_index(key).is_some(), "trick key {key}");
    }
    assert_eq!(skill_id_to_trick(0), None);
    assert_eq!(skill_id_to_trick(11), None);

    // Passive cards.
    assert_eq!(passive_from_skill_id(101), Some(Passive::Liver(1)));
    assert_eq!(passive_from_skill_id(104), Some(Passive::Liver(4)));
    assert_eq!(passive_from_skill_id(201), Some(Passive::Buzz(1)));
    assert_eq!(passive_from_skill_id(204), Some(Passive::Buzz(4)));
    assert_eq!(passive_from_skill_id(105), None);
    assert_eq!(passive_from_skill_id(205), None);

    // Rules: modeled ones have a tag; real unmodeled ones have a name but no tag.
    for (id, tag) in [
        (1, "double"),
        (2, "triple"),
        (3, "waterChaser"),
        (4, "hellspirytus"),
        (6, "astaquila"),
        (8, "suddenDeath"),
        (9, "brainFog"),
        (11, "armageddon"),
        (13, "demonsDecree"),
        (14, "lastCall"),
        (17, "femmesBlessing"),
        (19, "trickTax"),
    ] {
        assert_eq!(fam_skill_tag(id), Some(tag), "rule id {id}");
        assert_ne!(fam_skill_name(id), "(unknown rule)");
    }
    for id in [7, 12, 15, 18] {
        assert_eq!(fam_skill_tag(id), None);
        assert_ne!(fam_skill_name(id), "(unknown rule)");
    }

    assert_eq!(reroll_base_for_level(1), 10);
    assert_eq!(reroll_base_for_level(2), 20);
    assert_eq!(reroll_base_for_level(3), 30);
    assert_eq!(reroll_base_for_level(4), 40);
    assert_eq!(reroll_base_for_level(5), 50);
    assert_eq!(reroll_base_for_level(0), 50);
}

fn raw_state() -> RawSnapshot {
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
        deck: Vec::new(),
        hand: vec![RawCard { skill_id: 1, sealed: false }],
        fam_skills: vec![1],
        unlocked: vec![50],
        coins: Some(120),
        story_level: Some(2),
        player_level: Some(4),
        current_turn: Some(3),
        fam_rule_gauge: Some(1),
        notes: Vec::new(),
    }
}

#[test]
fn state_built_from_glasses_is_accepted_by_the_solver() {
    let raw = raw_state();
    let (state, _notes) = build_state(&raw);
    let st = state.expect("state built from glasses");
    // The live reader's state must pass the solver's own validation and produce a result.
    let out = reflux_solver::api::solve(&st).expect("solver accepts live-built state");
    assert!(out.ok);
    assert!(out.ev.is_finite() && (0.0..=1.0).contains(&out.ev));
    assert_eq!(st.shelf, vec!["hellquila", "hellmouth", "hellmouth"]);
    assert_eq!(st.hand.get("check"), Some(&1));
    assert!(out.actions.iter().any(|a| a.kind == "check"));
}

#[test]
fn state_built_from_drink_deck_works_before_pour() {
    let mut raw = raw_state();
    raw.glasses.clear();
    raw.deck = vec![10, 20, 20];
    let (state, notes) = build_state(&raw);
    let st = state.expect("state built from deck");
    assert_eq!(st.shelf.len(), 3);
    assert!(notes.iter().any(|n| n.contains("DrinkDeck")));
    let out = reflux_solver::api::solve(&st).expect("solver accepts deck-built state");
    assert!(out.ev.is_finite());
}

#[test]
fn revealed_positions_filled_only_when_all_glasses_are_open() {
    let mut raw = raw_state();
    raw.glasses[2].opened = true;
    let (state, notes) = build_state(&raw);
    let st = state.unwrap();
    assert_eq!(st.revealed, [None, None, None]);
    assert!(notes.iter().any(|n| n.contains("cannot map")));

    for g in raw.glasses.iter_mut() {
        g.opened = true;
    }
    let (state, _) = build_state(&raw);
    let st = state.unwrap();
    assert!(st.revealed.iter().all(|r| r.is_some()));
    let out = reflux_solver::api::solve(&st).expect("solver accepts fully revealed state");
    assert!(out.ev.is_finite());
}

#[test]
fn partial_or_bad_data_yields_notes_not_garbage() {
    // Not in a match.
    let mut idle = raw_state();
    idle.in_match = false;
    let (st, notes) = build_state(&idle);
    assert!(st.is_none());
    assert!(notes.iter().any(|n| n.contains("No drinking match")));

    // Missing player values.
    let mut raw = raw_state();
    raw.you_max = None;
    let (st, notes) = build_state(&raw);
    assert!(st.is_none());
    assert!(notes.iter().any(|n| n.contains("Could not read both players")));

    // Unknown drink id.
    let mut raw = raw_state();
    raw.glasses[1].drink_id = Some(9999);
    let (st, notes) = build_state(&raw);
    assert!(st.is_none());
    assert!(notes.iter().any(|n| n.contains("9999")));

    // Only 2 glasses and no deck.
    let mut raw = raw_state();
    raw.glasses.pop();
    let (st, notes) = build_state(&raw);
    assert!(st.is_none());
    assert!(notes.iter().any(|n| n.contains("No complete shelf")));

    // Demon's Blessing multiplier is reported.
    let mut raw = raw_state();
    raw.glasses[0].multiplier = Some(3.0);
    let (st, notes) = build_state(&raw);
    assert!(st.is_some());
    assert!(notes.iter().any(|n| n.contains("multiplier")));
}

#[test]
fn passive_sealed_and_unmodeled_cards_are_handled() {
    let mut raw = raw_state();
    raw.hand = vec![
        RawCard { skill_id: 1, sealed: false },
        RawCard { skill_id: 2, sealed: true },
        RawCard { skill_id: 101, sealed: false },
        RawCard { skill_id: 104, sealed: false },
        RawCard { skill_id: 203, sealed: false },
        RawCard { skill_id: 777, sealed: false },
    ];
    raw.fam_skills = vec![1, 15]; // Double + Hangover (not modeled directly)
    let (st, notes) = build_state(&raw);
    let st = st.expect("state");
    assert_eq!(st.hand.get("check"), Some(&1));
    assert_eq!(st.hand.get("doubleFist"), None, "sealed card left out");
    assert_eq!(st.hand.get("doubleFist"), None);
    assert_eq!(st.passive.liver, 5);
    assert_eq!(st.passive.buzz, 3);
    assert!(st.rules.double);
    assert!(notes.iter().any(|n| n.contains("sealed card")));
    assert!(notes.iter().any(|n| n.contains("Hangover")));
    assert!(notes.iter().any(|n| n.contains("777")));
    // Two active rule entries -> still just +1 bonus free Change.
    assert_eq!(st.change.as_ref().unwrap().free, 2);
}

#[test]
fn attach_failures_are_graceful() {
    // No game running: either not attached, or (if the user started the game) a real snapshot.
    let snap = read_snapshot(None);
    if !snap.attached {
        assert!(snap.state.is_none());
        assert!(!snap.notes.is_empty(), "must explain why it is not attached");
        assert!(snap.pid.is_none() || snap.pid.is_some());
    } else {
        // Game is running: snapshot must still be structurally valid.
        if let Some(st) = &snap.state {
            assert_eq!(st.shelf.len(), 3);
        }
    }
    // find_game_pid must never panic.
    let _ = find_game_pid();

    // A bogus pid can not attach.
    assert!(Process::attach(0xFFFF_FFFE).is_err());

    // Wrong pid with our read-only opener returns a snapshot with ok=false and a note.
    let bogus = read_snapshot(Some(0xFFFF_FFFE));
    assert!(!bogus.attached);
    assert!(bogus.state.is_none());
    assert!(!bogus.notes.is_empty());
}
