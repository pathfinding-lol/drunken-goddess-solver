# HTTP API

`reflux-solver serve` starts a small local HTTP server on `127.0.0.1:8787` (change it with
`--port N`). It serves the bundled web UI and three JSON endpoints. There is no authentication
and no telemetry: the server only listens on loopback and only reads local data.

All responses are JSON with `Content-Type: application/json; charset=utf-8` unless noted.
Errors always use the same shape:

```json
{ "ok": false, "error": "human readable message" }
```

| Status | When |
| ------ | ---- |
| 200 | Success |
| 400 | Invalid JSON body or invalid state values (for example a revealed glass that is not on the shelf) |
| 404 / 405 | Unknown path / wrong method |
| 500 | The solver panicked (caught; the server stays up) |

## `GET /api/health`

```json
{ "ok": true, "name": "reflux-solver", "version": "0.1.0" }
```

## `POST /api/solve`

Body: one `StateInput` JSON object (see below). Response: one `SolveOutput` JSON object.

### Request: `StateInput`

```json
{
  "you": { "alcohol": 19, "max": 23 },
  "femme": { "alcohol": 41, "max": 45 },
  "shelf": ["hellquila", "hellmouth", "hellmouth"],
  "revealed": [null, null, null],
  "hand": { "check": 1 },
  "ranks": { "check": 0 },
  "passive": { "liver": 0, "buzz": 0 },
  "rules": {
    "double": false, "triple": false,
    "demonsDecree": false, "lastCall": false, "femmesBlessing": false,
    "brainFog": false, "trickTax": false,
    "waterChaser": false, "hellspirytus": false, "astaquila": false,
    "suddenDeath": false, "armageddon": false
  },
  "unlocked": ["asmoretto", "lucifabsinthe"],
  "change": { "free": 1, "paid": 0, "base": 10, "coins": 100, "include": true }
}
```

* `shelf` - exactly three drinks, any order. Canonical keys: `hellmouth`, `hellquila`, `water`,
  `hellspirytus`, `astaquila` (shorthands `+1`, `+5`, `-3`, `+9`, `M`, `Q`, `W`, `H`, `A` are also
  accepted). House-special drinks map to `hellmouth` (+1) or `hellquila` (+5) because they behave
  the same inside a turn.
* `revealed` - optional known positions `[Left, Center, Right]` ("hellmouth", ... or `null`).
  Each revealed glass must exist on the shelf; revealed positions count as opened.
* `hand` - trick key -> count. Keys: `check`, `doubleFist`, `coolOff`, `demonsBlessing`, `bell`,
  `breakthrough`, `doping`, `heavenOrHell`, `pukeyKiss`, `resettingShot`.
* `ranks` - optional soul-upgraded base rank per trick: `0` = Lv.1, `1` = Lv.2, `2` = Lv.3,
  `3` = Lv.MAX. Default `0`.
* `passive.liver` - total levels of Demon's Liver cards in hand (minus that much alcohol this turn).
  `passive.buzz` - total levels of Bad Buzz cards in hand (plus that much alcohol this turn).
* `rules` - all default to `false`. `double` and `triple` are mutually exclusive (triple wins).
  Shelf rules (`waterChaser`, `hellspirytus`, `astaquila`, `suddenDeath`, `armageddon`) only
  change the Change shelf odds.
* `unlocked` - unlocked house-special drinks (`lucifabsinthe`, `belphemead`, `asmoretto` are +1;
  `satavodka`, `mammotreau`, `leviavit`, `beelzebourbon` are +5). Used for the Change odds only.
* `change` - optional; omit it to skip the Change analysis. `free` free Changes left (default 1),
  `paid` paid Changes already bought this turn (default 0), `base` reroll base cost (default 10:
  Lv.1 10, Lv.2 20, Lv.3 30, Lv.4 40, Challenge 50 or 60), `coins` current coins, `include`
  (default true). Paid Change number k costs `k * base * multiplier`.

### Response: `SolveOutput`

```json
{
  "ok": true,
  "solver": "reflux-solver",
  "version": "0.1.0",
  "ev": 0.6762,
  "outcomes": {
    "win_now": 0.5, "overkill": 0.0, "bust": 0.0, "draw": 0.0, "cont": 0.5
  },
  "actions": [
    { "label": "Play Check on Left glass", "kind": "check", "ev": 0.6762, "detail": "reveals Left" }
  ],
  "plan": {
    "label": "Play Check on Left glass",
    "kind": "action",
    "prob": 1.0,
    "ev": 0.6762,
    "children": [
      {
        "label": "Left shows +5 (33.3%)",
        "kind": "branch",
        "prob": 0.3333,
        "ev": 0.71,
        "children": [
          {
            "label": "Pick Center glass",
            "kind": "pick",
            "prob": 1.0,
            "ev": 0.65,
            "outcomes": { "win_now": 0.5, "overkill": 0.0, "bust": 0.0, "draw": 0.0, "cont": 0.5 }
          }
        ]
      }
    ]
  },
  "change": {
    "lock_ev": 0.6762,
    "change_ev": 0.6011,
    "verdict": "lock",
    "free_left": 1,
    "next_cost": 0,
    "shelves": [
      { "shelf": ["+1", "+1", "+5"], "prob": 0.45, "lock_ev": 0.58 }
    ],
    "note": "Shelf odds use the Ver.1.0.2 dealing rules..."
  },
  "warnings": []
}
```

* `ev` - best round win probability with optimal play this turn. `outcomes` is the breakdown along
  the recommended line: `win_now`, `overkill` (a subset of `win_now`, Femme busting at max + 10 or
  more), `bust`, `draw` (both bust: rematch), `cont` (round continues to the next turn). They sum
  to 1.
* `actions` - every legal first action with its round win chance, best first. `kind` is one of
  `proceed`, `check`, `doubleFist`, `coolOff`, `demonsBlessing`, `bell`, `breakthrough`,
  `heavenOrHell`, `pukeyKiss`, `pick`, `pick2`.
* `plan` - the recommended line as a tree. `prob` on a child node is the conditional chance of
  that reveal/proc branch given its parent. `outcomes` appears on pick nodes.
* `change` - present only when `change.include` is true. `verdict` is `lock`, `change` or `none`
  (cannot afford a Change). `change_ev` is `null` when no Change is affordable. `shelves` lists up
  to the 15 most likely shelves after a Change with their optimal lock-in value.
* `warnings` - notes about cards that are not part of the turn search (`Doping`, `Resetting
  Shot`), Trick Tax coin spending, or an already-busted state.

Notes: statistics are probabilities in `[0, 1]`. Continuation values assume no cards in hand on
later turns, no future Femme rules, and the base shelf distribution with one free Change each
turn. Card draws from drunk bottles and the 99-round Challenge scaling are not modelled.

## `GET /api/live`

Optional query: `?pid=N` to target a specific game process. Response: a `LiveSnapshot`:

```json
{
  "ok": true,
  "attached": true,
  "pid": 12345,
  "phase": "TrickPhase",
  "state": { "...": "same shape as StateInput, or null" },
  "notes": ["read BCS_MainGameSubsystem", "..."],
  "raw": { "objects": { "...": "debug fields read from the game" } }
}
```

When the game is not running, `attached` is `false`, `state` is `null` and `notes` explains why.

## Examples

```sh
# health
curl -s http://127.0.0.1:8787/api/health

# solve a state from a file
curl -s -X POST http://127.0.0.1:8787/api/solve \
  -H "Content-Type: application/json" \
  --data-binary @examples/turn.json

# human-readable result from the CLI instead
reflux-solver solve examples/turn.json --text

# live game state (read-only)
curl -s http://127.0.0.1:8787/api/live
reflux-solver live --json
```
