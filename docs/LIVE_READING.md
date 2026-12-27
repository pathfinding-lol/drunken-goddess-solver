# Live reading — reading the real game state

`reflux-solver` can read the turn state directly from the running game instead of asking you to
type it in. This document explains how that works, what is verified, what still needs a live test,
and how to repair it when the game updates.

> **Status:** read-only, and tested on saved data and id mapping. The live pointer chain and
> reflection have **not yet been tested against a running game**; see
> ["What is verified and what is not"](#what-is-verified-and-what-is-not). If a value is wrong or
> missing, type it in the UI; the solver works without the game.

The reader is **external and read-only**:

- It opens the game process with `PROCESS_VM_READ | PROCESS_QUERY_INFORMATION` and calls
  `ReadProcessMemory`. It never writes memory.
- It installs nothing: no DLL, no `version.dll` proxy, no UE4SS, no mod folder. Nothing is placed
  in the game directory.
- It uses no network. Everything runs locally on your PC.

## Quick use

```powershell
# while Drunken Goddess Reflux is running and a round is in progress
.\target\release\reflux-solver.exe live            # short human summary
.\target\release\reflux-solver.exe live --json     # full snapshot (state + notes + raw diagnostics)
.\target\release\reflux-solver.exe live --solve    # read, then solve and print the report
```

Or start the local UI (`.\target\release\reflux-solver.exe serve`) and press **Read from game**.
The web page polls `GET /api/live` and fills the solver form when a match is live.

When the game is not running the command prints a clear "not running" snapshot and exits with
code 1; it never crashes.

## Target build

| Item | Value |
| --- | --- |
| Game | Drunken Goddess Reflux (`PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe`), Steam app 4150720 |
| Engine | Unreal Engine 5.8, Win64 Shipping |
| Target build | `27430232` (Ver.1.0.2) |
| Offsets source | `reference/offsets_27430232.json` (from Synalix/RefluxMenu, MIT) |
| Embedded copy | compiled into the binary with `include_str!`; override with `REFLEX_SOLVER_OFFSETS=<file.json>` |

The reader resolves struct fields **by UE property name** at runtime, not by hardcoded field
offsets. Only the top-level RVAs in the offsets JSON are fixed. That means small patches that move
fields inside a class usually keep working without changes.

## Object graph

```text
module_base
 ├─ + rvaFNamePool      → FNamePool (names for classes and properties)
 ├─ + rvaMatchManager   → UWorld*
 │    └─ UWorld + matchOff1 (0x9F0): subsystem map  (TSparseArray data ptr, count at +8, stride 0x18)
 │         ├─ BCS_MainGameSubsystem        (class name checked)
 │         │    ├─ MainGameDirector (+0xA8 fallback)   null outside a drinking match
 │         │    ├─ Player          → fighter → DrinkerStatus → AlcoholCurrent / AlcoholMax
 │         │    ├─ Bartender       → fighter → DrinkerStatus → AlcoholCurrent / AlcoholMax
 │         │    ├─ GlassPlacementHandler → GlassesOnBoard[]  (3 glass objects)
 │         │    │      └─ glass: DrinkData→DrinkID, bIsOpenedToPlayer, SelectedBy, EffectToDrink.Multiplier
 │         │    ├─ DrinkDeck[]     (3 drink assets; used before the glasses are poured)
 │         │    ├─ CurrentFamSkills[] → SkillItemID  (active Femme rules)
 │         │    ├─ CurrentTurn, FamRuleGauge
 │         └─ BCS_PlayerProgressSubsystem   (also reachable via rvaRunManager chain)
 │              ├─ CurrentSkillItems[] → SkillItemID, bIsSealed   (the hand)
 │              ├─ UnlockedDrinks[] → DrinkID                       (house specials for Change odds)
 │              ├─ CurrentCoins, CurrentGameLevel, CurrentPlayerLevel
 └─ (fixed fallbacks) matchOff2 slot 0x398, playerFighterOff 0xB0, femmeFighterOff 0xB8,
    intoxCompOff 0x340, AlcoholCurrent +0x124, AlcoholMax +0x12C
```

### Field resolution

All property offsets are found with the same UE reflection walk that RefluxMenu uses (see
`reference/memory_backend.h`):

1. `UObject::ClassPrivate` at `+0x10`; `UClass::NamePrivate` at `+0x18` gives the class FName.
2. `UStruct::ChildProperties` at `+0x50` walks the linked list of `FField` properties:
   `Next` at `+0x18`, property name FName at `+0x20`, property offset at `+0x44` (int32).
3. The field type name comes from `FField::ClassPrivate` (`+0x08`) → `+0x08`.
   For `StructProperty`, the UScriptStruct pointer is at `+0x70`, so nested structs such as
   `EffectToDrink.Multiplier` can be resolved by name too.
4. Super-structs are walked via `UStruct::SuperStruct` (`+0x40`) up to engine base classes.
5. FNames are read from the pool at `rvaFNamePool`: block = `idx >> 16`, byte offset =
   `(idx & 0xFFFF) * 2`, block pointer at `pool + block * 8`; the 16-bit header holds the wide flag
   (bit 0) and length (`(hdr >> 6) & 0x3FF`). Index 0 must read `"None"`; if it does not, the reader
   scans ±0x60000 around the RVA for the pool, like RefluxMenu's `DiscoverFNamePool`.

Every pointer is range-checked (`0x10000 .. 0x7FFFFFFFFFFF`) and the `DrinkerStatus` component class
is verified as `BCS_DrinkerStatusComponent` before its values are trusted. A failed step becomes a
note, not a garbage number.

## Mapping to the solver state

`src/live/state.rs` first collects a `RawSnapshot` (plain ids and numbers), then a pure function
`build_state(&RawSnapshot) -> (Option<StateInput>, Vec<String>)` maps it:

| Game value | Solver field |
| --- | --- |
| `DrinkerStatus.AlcoholCurrent` / `AlcoholMax` (player, Femme) | `you.alcohol/max`, `femme.alcohol/max` |
| Glass `DrinkData.DrinkID` or `DrinkDeck[].DrinkID` | `shelf`: 10/50/60/70 → `hellmouth` (+1), 20/80/90/100/110 → `hellquila` (+5), 30 → `water`, 40 → `hellspirytus`, 120 → `astaquila` |
| `bIsOpenedToPlayer` on all three glasses | `revealed[i]` (only when all three are open; see limits) |
| `CurrentSkillItems[].SkillItemID` (unsealed) | `hand`: 1 check, 2 doubleFist, 3 coolOff, 4 demonsBlessing, 5 bell, 6 breakthrough, 7 doping, 8 heavenOrHell, 9 pukeyKiss, 10 resettingShot |
| Skill ids 101–104 / 201–204 | `passive.liver` (sum of levels) / `passive.buzz` |
| `CurrentFamSkills[].SkillItemID` | `rules`: 1 double, 2 triple, 3 waterChaser, 4 hellspirytus, 6 astaquila, 8 suddenDeath, 9 brainFog, 11 armageddon, 13 demonsDecree, 14 lastCall, 17 femmesBlessing, 19 trickTax |
| `UnlockedDrinks[].DrinkID` | `unlocked` (house specials 50–110) |
| `CurrentCoins`, `CurrentGameLevel` | `change.coins`, `change.base` (level 1–4 → 10/20/30/40, level 5 → 50) |
| active rules present | `change.free` estimate: 1 + 1 |

Phase names in the snapshot: `NotRunning`, `NotInMatch`, `BoardReroll` (deck shown, glasses not
poured), `TrickPhase`, `SelectGlass`, `InMatch`.

## Known limits (shown in `notes`)

- **Revealed positions:** `GlassesOnBoard` is an array, not the visual Left/Center/Right layout.
  If only one or two glasses are opened, the reader cannot say which visual slot they are, so
  `revealed` stays empty and the solver treats the shelf as symmetric. When all three glasses are
  open, positions are filled (order is irrelevant then). You can always type the known glass in the
  UI instead.
- **Card levels:** `SkillItemRanks` is a TMap and is not parsed. Cards are solved at Lv.1 unless
  you set their levels in the UI.
- **Free / paid Changes:** the exact per-turn reroll count lives on the active board ability
  (`RerollCount` on `GA_MainGameState_PlayDrinkToBoard`), which this reader does not resolve. The
  estimate is 1 free Change, +1 when a Femme rule is active, and 0 paid Changes. Soul bonuses and
  an already-used free Change are not read; adjust in the UI.
- **Demon's Blessing multiplier:** `EffectToDrink.Multiplier` is read and reported, but the solver
  input has no per-glass multiplier field, so a non-1 multiplier produces a warning.
- **Unmodeled rules:** Chaos Trick, Limit, Hangover and Prohibition are read from the rule list
  and named in the notes. Their effect on the hand is already reflected by the cards and sealed
  flags in memory.
- **Challenge round 11+:** reroll base 60 is not derived automatically (reported as 50).

## What is verified and what is not

Verified now (no game needed):

- Offsets JSON parsing and the embedded build-27430232 table.
- FName index arithmetic, id mapping tables (drinks, cards, passives, rules, reroll base).
- `build_state` on glasses, on the pre-pour deck, with revealed glasses, sealed/passive cards,
  unmodeled rules, and malformed/partial data.
- A state built by the reader passes `api::solve` and produces a result.
- Graceful behavior with the game closed and with bogus pids (no panic).

Not verified here (the game was not running while this was written):

- The live pointer chain and reflection on the current build. The offsets and property names come
  from two working readers for build 27430232 (`reference/memory_backend.h`,
  `reference/pukey-ai_PukeyHelper_main.lua`), but pointer offsets, the subsystem-map entries and
  property names should be checked once with the game open.

### Live test checklist

1. Start the game, finish loading into the bar and start a round.
2. Run `.\target\release\reflux-solver.exe live --json`.
3. Check in `raw`:
   - `fname_pool_ok: true`, `world` is a heap-looking pointer, `main_subsystem` and
     `progress_subsystem` are non-null.
   - `raw.you_alcohol/you_max/femme_alcohol/femme_max` match the screen.
   - `raw.glasses` has three entries with sensible `drink_id`s; `raw.hand` lists the cards on screen.
   - `raw.fam_skills` lists the active rule ids (empty when no rule is active).
   - `raw.unlocked` lists the house specials you have unlocked.
4. Check `state.shelf` matches the three drinks shown before the shuffle, then run
   `.\target\release\reflux-solver.exe live --solve` and compare the advice with the UI.
5. If a step fails, read `notes` — each failure names the exact property or pointer that failed.

### If the game patches

1. Get new RVAs and offsets in the same JSON shape (RefluxMenu publishes them under `offsets/` for
   each build) and save the file anywhere; set `REFLEX_SOLVER_OFFSETS=C:\path\to\offsets.json`.
2. The FNamePool RVA is auto-scanned if verification fails; the scanner also helps confirm the
   build matches.
3. If a property was renamed in a patch, update the name in `read_intox` / `read_glasses` /
   `read_hand` in `src/live/state.rs` (the names come from the UE reflection dump, e.g. from
   UE4SS or the public decode).
4. Run `cargo test --test live_tests` and repeat the live checklist.

## Source layout

| File | Role |
| --- | --- |
| `src/live/process.rs` | Toolhelp process/module lookup, `OpenProcess` read-only, typed memory reads |
| `src/live/ue5.rs` | FNamePool, class names, UStruct property walk, TArray, subsystem map, offsets JSON |
| `src/live/state.rs` | Id mapping, `RawSnapshot`, `build_state`, `read_snapshot` orchestration |
| `src/live/mod.rs` | Public `LiveSnapshot`, `find_game_pid`, `read_snapshot` |
| `tests/live_tests.rs` | Pure mapping tests and graceful-failure tests |

## Credits

- Offsets and the UE5 reflection technique: Synalix/RefluxMenu (`reference/memory_backend.h`,
  `reference/offsets_27430232.json`, MIT).
- Property and object names: the decoded rules and UE4SS helper mod in AcrylicShrimp/pukey-ai
  (`reference/pukey-ai_PukeyHelper_main.lua`, `reference/pukey-ai_game-rules.md`).
