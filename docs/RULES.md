# Rules — Drunken Goddess Reflux Ver.1.0.2

This is the rules reference for what `reflux-solver` models. Every number and formula comes from
the decoded shipping build described in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md) and matches the
installed game (`build 27430232`, Ver.1.0.2).

A **showdown** is a drinking duel against Femme Soule. Each side has a current alcohol value and a
maximum. Reaching **or exceeding** your own max makes you puke and bust: hitting the exact max is a
loss. The player who busts alone loses the round; if Femme busts alone you win; if both bust it is a
**draw rematch**.

---

## 1. The turn loop

1. **Pour.** Three glasses are poured from the drink pool. The player sees the three drinks (the
   multiset, e.g. `5-1-1`), then the glasses are shuffled into **Left / Center / Right**; positions
   are hidden.
2. **Lock in or Change.** *Lock in* accepts the shelf. *Change* discards it and deals a new one.
   The first Change each turn is free; extra Changes cost coins.
3. **Trick phase.** Play any number of Drunken Deception cards from hand (Check, Cool Off,
   Demon's Blessing, Heaven or Hell) in any order, then either Proceed or play one forcing card
   (Double-Fist, Bell of Confusion, Breakthrough, Pukey Kiss). A forcing card ends the trick phase
   immediately and must be last.
4. **Glass pick.** Pick one glass (or two with Double-Fist). Femme picks uniformly at random from
   the remaining glasses — she never looks at their contents.
5. **Cheer (resolution).** **Femme drinks first, then the player always drinks** (unless
   Breakthrough skipped the player's pick), even if Femme already busted. Then busts are checked.
6. **Draw / next turn.** If nobody busted, each glass the player drank gives a random card
   (Check 70% / Double-Fist 20% / Cool Off 10%, plus the house-special's own card). If the player
   drank a house special, its card is guaranteed. Active Femme rules end after the turn, and every
   third glass Femme drinks fills her rule gauge (a new rule is suggested at 3).

The solver searches steps 3–5 exactly; steps 1–2 are handled by the Change model, and step 6 is
valued by a continuation table (see [`SOLVER.md`](SOLVER.md)).

---

## 2. Drinks and the shelf

| Drink | ABV | Class in solver | Card it gives | Notes |
|---|---|---|---|---|
| Hellmouth | +1 | `M` | — | base weak drink, unlocked from the start |
| Hellquila | +5 | `Q` | — | base strong drink, unlocked from the start |
| Water | −3 | `W` | — | transform-only; **ignores per-glass multipliers** (Demon's Blessing, Double/Triple) |
| Hellspirytus | +9 | `H` | — | transform-only |
| Lucifabsinthe | +1 | `M` | Heaven or Hell | Prideful Soul I |
| Belphemead | +1 | `M` | Bell of Confusion | Slothful Soul I |
| Asmoretto | +1 | `M` | Pukey Kiss | Lustful Soul I |
| Satavodka | +5 | `Q` | Breakthrough | Wrathful Soul I |
| Mammotreau | +5 | `Q` | Demon's Blessing | Greedy Soul I |
| Leviavit | +5 | `Q` | Resetting Shot | Envious Soul I |
| Beelzebourbon | +5 | `Q` | Doping | Gluttonous Soul I |
| Astaquila | = Femme's current alcohol | `A` | — | transform-only; ABV follows Femme's alcohol at the moment the glass is resolved |

**Strong** means ABV ≥ 4, **weak** means ABV < 4. Inside a single turn only the behaviour class
matters: every 1-ABV house special behaves exactly like Hellmouth, every 5-ABV house special
behaves like Hellquila. TP, card draws and the identity of the house special only matter for later
turns.

### Shelf dealing (`SetupDrinkDeck`)

The shelf shape is drawn from four patterns:

| Strong glasses | Weak glasses | Chance |
|---|---|---|
| 1 | 2 | 45% |
| 2 | 1 | 45% |
| 0 | 3 | 5% |
| 3 | 0 | 5% |

Each slot then draws a drink of its tier:

- Base drink (Hellquila for strong, Hellmouth for weak) versus the **unlocked** house specials of
  that tier.
- `base_rate = clamp(100 − 10 × n_specials, 60, 100)`; each unlocked special has weight `50`.
  With no specials the base drink is automatic. With one special the split is 90:50 in favour of
  the base; with two 80:50 each, and so on.
- Rule transforms are then applied to each glass in this order (first hit wins):
  1. **Armageddon** — strong → Hellspirytus, weak → Water (already chosen at sampling).
  2. **Astaquila rule** — Hellquila → Astaquila.
  3. **Hellspirytus rule** — Hellmouth → Hellspirytus (100%); any other strong drink → Hellspirytus
     (20%); otherwise unchanged. A successful transform stops here.
  4. **Water Chaser** — 30% chance to turn the glass into Water.
  5. Base game transform rules (Hellmouth → Water 30%, Hellmouth → Hellspirytus 100% when the
     target is unlocked) are dormant in the release build because Water and Hellspirytus are never
     unlocked as drawable drinks.
- With **Sudden Death**, every slot uses the strong sampler and only ABV 5 or 9 candidates are
  kept (Hellquila, Hellspirytus, unlocked 5-ABV specials).
- With **Water Chaser**, Water enters the weak candidate pool; with **Sudden Death**,
  Hellspirytus enters the candidate pool.

Without active rules the shelf is always one of four ABV patterns: `1-1-1` (5%), `5-1-1` (45%),
`5-5-1` (45%), `5-5-5` (5%).

### Change (reroll) cost

- Each turn starts with **one free Change**, plus bonuses (the game grants **+1 when any Femme rule
  is active**; souls and Cursed Souls can add more).
- Paid Changes this turn cost **(number of paid Changes already bought + 1) × base × coin
  multiplier**, where the multiplier is 1 normally, 2 under Double, 3 under Triple.
- Base cost by level: Level 1 = 10, Level 2 = 20, Level 3 = 30, Level 4 = 40. Challenge mode = 50
  (60 from round 11 onward).
- So paid Changes escalate: 1×, 2×, 3× the base cost.

---

## 3. Drunken Deception cards

Requirements are listed for **Lv.1 / Lv.2 / Lv.3 / Lv.MAX**. A card's base rank (unlocked by soul
upgrades) is 0–3; its **effective rank** is the highest rank up to the base rank whose requirement
your **current** alcohol meets. Requirements are checked against your current alcohol, so cooling
off can drop the effective rank of cards you play afterwards. If even Lv.1 is not met, the card is
unusable. **Brain Fog adds +20** to every requirement.

| Card | Needs (Lv.1 / 2 / 3 / MAX) | Effect |
|---|---|---|
| **Check** | 1 / 13 / 25 / 37 | Reveals one unopened glass. Lv.2/3/MAX: 30% / 60% / 90% chance to also reveal one random other unopened glass. |
| **Double-Fist** (force) | 2 / 14 / 26 / 38 | Pick and drink **two** glasses. Lv.2/3/MAX: 10% / 25% / 50% chance to halve your positive alcohol gain for the turn (truncated). |
| **Cool Off** | 2 / 14 / 26 / 38 | Alcohol −8 / −8 / −8 / −10; your **max** drops by 3 / 2 / 1 / 1 (persists for the whole run). If your max reaches 0: immediate self-destruct (END06, loses even with lives). If your alcohol is at or above the new max after cooling: you bust. |
| **Demon's Blessing** | 10 / 22 / 34 / 46 | Choose a glass: its ABV multiplier becomes ×2 / ×3 / ×4 / ×5 (multipliers stack, capped at ×125). **Reveals that glass** (branches the belief). |
| **Bell of Confusion** (force) | 10 / 22 / 34 / 46 | Pick one glass; at resolution 50% / 70% / 90% / 100% chance Femme drinks **both** remaining glasses instead of one random glass. |
| **Breakthrough** (force) | 2 / 14 / 26 / 38 | Smash one glass of your choice; **you do not pick and do not drink**. Femme picks uniformly from the two remaining glasses. Future only: 50% / 100% / 100% chance for 1 / 1 / 2 Checks next draw (0% at Lv.1). |
| **Doping** | 1 / 13 / 25 / 37 | No effect on this turn. Future only: draw one Demon's Liver (Lv. = card rank + 1) per glass you drank. |
| **Heaven or Hell** | 2 / 14 / 26 / 38 | Choose a glass and a desired side (Water or Hellspirytus). With hit chance 50% / 70% / 100% / 100% the glass becomes the desired drink; on a miss it becomes the other one. It becomes opened and its multiplier resets to ×1. |
| **Pukey Kiss** (force) | max − 4 / max − 3 / max − 2 / max − 1 | Pick one glass. Your alcohol gain from this turn is set to 0 and the positive part of it, `max(0, delta)`, is moved onto Femme (Demon's Decree and Last Call apply to that transfer). You never bust from your drink. After the next draw your hand is empty; future only: keep 0 / 1 / 2 / 3 Checks. |
| **Resetting Shot** | 2 / 14 / 26 / 38 | No direct effect on this turn. Replaces active cards in hand with random ones (and future Check draws at 25% / 50% / 100% for 1 Check). |

**Difference from earlier community guides:** in Ver.1.0.2 the old "third Cool Off in a round is an
instant bust" rule is **not** active (`SelfDestructUseCount` is unused). Cool Off only self-destructs
when your max actually reaches 0 (e.g. four Lv.1 uses from max 15: 15 → 12 → 9 → 6 → 3, fifth use
3 → 0). The solver follows the decoded Ver.1.0.2 behaviour.

### Passive cards in hand

- **Demon's Liver Lv.1–4**: −1 to −4 alcohol on your turn.
- **Bad Buzz Lv.1–4**: +1 to +4 alcohol on your turn.

Both are summed over the whole hand and added **once** to your total turn delta (not per glass).
They disappear after two turns. In the solver they are the `passive.liver` and `passive.buzz`
inputs and are applied as `hand_offset = buzz − liver`.

---

## 4. Femme's rules

Femme's rule gauge fills by the number of glasses she drinks (× the Double/Triple multiplier). At 3
a rule is suggested for the next turn. Rules last one turn. The rule solver models:

| Rule | Effect in the current turn | Effect on new shelves |
|---|---|---|
| **Double** | ABV ×2, coin costs ×2, gauge ×2 | — |
| **Triple** | ABV ×3, coin costs ×3, gauge ×3 | — |
| **Demon's Decree** | Femme's turn delta is inverted: if raw delta > 0 → `−min(delta, max(0, her alcohol))`; if raw delta < 0 → `−delta` (clamped ±99). | — |
| **Last Call** | Femme only busts if she lands at max + 10 or more. If her raw total lands in `[max, max + 9]`, her alcohol is set to `max(0, max − 6)` instead. | — |
| **Femme's Blessing** | After both drank: if your actual turn delta ≤ Femme's actual turn delta, your max drops by 10 for the remainder of the round (and you immediately bust if your alcohol is at or above the new max). Pukey Kiss counts your turn delta as 0; Breakthrough (you did not drink) skips the check. | — |
| **Brain Fog** | All card requirements +20. | — |
| **Trick Tax** | Every card costs 100 × coin multiplier to play. | — |
| **Water Chaser** | — | 30% chance per glass to become Water. |
| **Hellspirytus** | — | Hellmouth → Hellspirytus (100%); strong drinks → Hellspirytus (20%). |
| **Astaquila** | Halves Femme's current alcohol when the rule activates (already reflected in the state you enter). | Hellquila → Astaquila. |
| **Sudden Death** | — | New shelves only contain ABV 5 or 9 drinks. |
| **Armageddon** | — | New shelves are only Water (weak slots) and Hellspirytus (strong slots). |
| **Limit** | Locks one card type for the turn; all other active cards are sealed. Enter the cards you can still use; sealed cards are simply not in your hand. | — |
| **Hangover** | Turns a random card into Bad Buzz Lv.1 on activation. Enter the resulting Bad Buzz in `passive.buzz`. | — |
| **Prohibition** | Seals random cards on activation (Check 25%, others 1/3, at least one). Leave sealed cards out of your hand. | — |
| **Chaos Trick** | Randomises active cards in hand on activation. Enter the hand you were dealt. | — |

Inferno Seven and Blind Shuffle are disabled in Ver.1.0.2.

---

## 5. Resolution (Cheer) — exact order and formulas

Let `rule_mult` = 3 under Triple, else 2 under Double, else 1. Let `glass_mult[slot]` be that
glass's Demon's Blessing multiplier (default 1).

1. **Femme's picks → raw delta.** For each glass she picked:
   `value = base` if the glass is Water; otherwise `clamp(base × rule_mult × glass_mult, −99, 99)`.
   `base` is the drink's ABV, or for Astaquila Femme's alcohol **before** she drinks.
   Sum the values → `fam_raw`.
2. **Femme rule effects.** Apply Demon's Decree inversion to `fam_raw` (formula above). Compute
   `next = max(0, fam_alcohol + delta)`. Under Last Call, if `next ∈ [fam_max, fam_max + 9]`, the
   delta becomes `max(0, fam_max − 6) − fam_alcohol`. Then
   `fam_after = max(0, fam_alcohol + delta)`, `fam_busted = fam_after ≥ fam_max`.
   **Overkill** = `fam_busted && fam_after − fam_max ≥ 10`.
3. **Player's picks → raw delta.** For each glass you picked: same value formula, except Astaquila
   uses Femme's alcohol **after her drink** (since she drinks first). Sum → `player_raw`.
   `delta = player_raw + hand_offset`.
   With a successful Double-Fist halving and `delta > 0`: `delta = trunc(delta / 2)`.
   - Normal: `player_after = max(0, you + delta)`, `player_busted = player_after ≥ your max`,
     `player_turn_delta = delta`.
   - **Pukey Kiss**: `player_turn_delta = 0`, `player_after = you`, you never bust; the transferred
     amount is `max(0, delta)` and is applied to Femme with the same Demon's Decree / Last Call
     logic as step 2 (using Femme's current alcohol), then Femme's bust/overkill check.
4. **Femme's Blessing.** If the rule is active, both sides drank, and
   `player_turn_delta ≤ fam_turn_delta`: `your_max = max(0, your_max − 10)`; if
   `player_after ≥ your_max` then you bust.
5. **Outcome.** Both busted → **draw** (rematch: both reset to 0, max penalties kept, hand kept).
   Femme busted only → **win**. You busted only → **lose**. Neither → next turn from the new
   alcohol values (with any max penalty kept).
6. Glass multipliers on a slot belong to the slot and survive until the glass is drunk. Heaven or
   Hell resets its target's multiplier to 1.

Cards drawn from the player's glasses, hand-limit discards, the next Femme rule suggestion, and
coin rewards (base victory coins and +5 per overkill point) do not affect who wins the current
round and are outside the turn solver.

---

## 6. Related pages

- [SOLVER.md](SOLVER.md) — how the solver searches this game exactly.
- [DATA_PROVENANCE.md](DATA_PROVENANCE.md) — where every table comes from.
- `reference/pukey-ai_game-rules.md` — the full decoded C++-level specification and function
  addresses.
- `data/*.json` — the clean numeric tables used to build this crate.
