# The `.pukey` weight format (PUKEYWT1)

Reverse-documented from `vendor/pukey-engine/src/cpu_infer.rs` (`save_pukey`, `load_pukey`,
`write_*`/`read_*`, `infer_actor_*`) and `vendor/pukey-engine/src/lib.rs` (`ModelArch`,
`expected_pukey_bytes`). Reader/writer and a numpy reference forward pass:
`tools/policy/pukey_io.py`, tested by `tools/policy/test_pukey_io.py`.

`reference/pukey-ai/release-v9/model.pukey` = 6,163,888 bytes, 103 tensors, 1,540,861 parameters
(758,128 in the actor path: actor trunk + 9 actor heads).

## Byte layout

All integers are little-endian `u32`; all floats are little-endian `f32`. No padding.

| Offset | Size | Content |
|---:|---:|---|
| 0 | 8 | magic `PUKEYWT1` |
| 8 | 4 | version = 1 |
| 12 | 56 | 14 × u32 header fields (below) |
| 68 | rest − 8 | payload: tensors in the fixed order below |
| len − 8 | 8 | FNV-1a 64 checksum (`u64` LE) over bytes `[0, len − 8)` |

FNV-1a 64: offset basis `0xcbf29ce484222325`, prime `0x100000001b3`.

### Header fields

| Index | Field | v9 value | Checked by Rust loader |
|---:|---|---:|---|
| 0 | `obs_dim` | 398 | = `OBS_DIM` |
| 1 | `global_dim` | 182 | = `GLOBAL_DIM` |
| 2 | `slot_dim` | 24 | = `SLOT_DIM` |
| 3 | `offer_dim` | 48 | = `OFFER_DIM` |
| 4 | `num_actions` | 48 | = `NUM_ACTIONS` |
| 5 | `hidden_dim` | 256 | arch |
| 6 | `entity_dim` | 64 | arch |
| 7 | `attn_heads` | 4 | arch |
| 8 | `token_ffn_dim` | 128 | arch |
| 9 | `entity_head_hidden` | 64 | arch |
| 10 | `critic_head_hidden` | 128 | arch |
| 11 | `moe_experts` | 4 | arch |
| 12 | `moe_expert_dim` | 64 | arch |
| 13 | `num_value_bins` | 65 | = `NUM_VALUE_BINS` |

The file length must equal the size implied by these fields exactly (`expected_pukey_bytes`).
`ModelArch::STUDENT_256` = the v9 values above; `TEACHER_512` doubles the widths.

### Tensor encoding

- **linear** (`<name>.w`, `<name>.b`): `u32 in_dim`, `u32 out_dim`, `out_dim*in_dim` f32 weights
  row-major (`w[o][i]`), `out_dim` f32 bias. `y = W x + b`.
- **layernorm** (`<name>.w`, `<name>.b`): `u32 dim`, `dim` f32 gain, `dim` f32 bias.
  `y = (x − mean) / sqrt(var + 1e-5) * w + b` (population variance).
- **moe** (not a tensor of its own): layernorm `ln`, then linear `router`, `fc1`, `fc2`.

### Payload order

1. `actor.trunk`: `global_enc` (lin 182→64), `slot_enc` (lin 24→64), `offer_enc` (lin 48→64),
   `attn_ln` (ln 64), `attn_qkv` (lin 64→192), `attn_out` (lin 64→64), `tok_ffn_ln` (ln 64),
   `tok_ffn1` (lin 64→128), `tok_ffn2` (lin 128→64), `in_proj` (lin 502→256),
   `moe1` {`ln` (ln 256), `router` (lin 256→4), `fc1` (lin 256→512), `fc2` (lin 512→256)},
   `moe2` {same}, `final_ln` (ln 256).
2. `actor` heads (all linear): `board` (256→2), `trick_family` (256→12), `slot_fc1` (320→64),
   `slot_fc2` (64→6), `discard` (256→15), `fam_rule` (256→2), `shop_decision` (256→2),
   `offer_fc1` (320→64), `offer_fc2` (64→1).
3. `critic.trunk`: same layout as `actor.trunk`.
4. `critic` heads (all linear): `value_fc1` (256→128), `value_fc2` (128→65),
   `survival_fc1` (256→128), `survival_fc2` (128→3).
5. `bin_centers`: 65 f32 (`0.0 + k * 99/64`, k = 0..64; no length prefix).

`cat_d = global_dim + 5*entity_dim = 502`; `moe_d = hidden_dim + moe_experts*moe_expert_dim = 512`.

## Forward pass (actor path, `infer_actor_one`)

Observation `obs` f32[398] = global[182] | 3 slot tokens[24] | 3 offer tokens[48].
`SLOT_INTACT_OFFSET = 12`, `OFFER_PRESENT_OFFSET = 0` mark a token as "present" when `> 0.5`.

1. **Tokens (7 of dim 64)**: `tok[0] = global_enc(obs[0:182])`;
   `tok[1+s] = slot_enc(obs[182+24s : +24])` if its flag > 0.5 else zeros;
   `tok[4+k] = offer_enc(obs[182+72+48k : +48])` if its flag > 0.5 else zeros.
2. **Transformer block over the active tokens only** (index 0 + present slots + present offers):
   `x' = LN_attn(x)`; `qkv = attn_qkv(x')` (one 64-vector per token: q, then k, then v);
   4 heads of 16 dims, full self-attention over active tokens, scale `1/sqrt(16)`, softmax;
   `x += attn_out(ctx)`; `x += tok_ffn2(silu(tok_ffn1(LN_ffn(x))))`.
3. **Pooling**: `cat = [global(182) | tok[0](64) | mean&max over present slot tokens (128) |
   mean&max over present offer tokens (128)]` = 502; mean of none = zeros, max of none = zeros.
4. **Trunk**: `h = in_proj(cat)`; two MoE blocks; `h = final_ln(h)` (256).
   Each MoE block: `x = LN_ln(h)`; `p = softmax(router(x))`; `gates = p / ||p||_2`;
   `H = silu(fc1(x))` (512 = 256 shared + 4 experts × 64); expert chunk `e` is multiplied by
   `gates[e]` (the shared 256 dims are not scaled); `h += fc2(H)`.
5. **Heads** (log-probabilities, masked actions → −1e9):
   - board `[0,1]`: `log_softmax(board(h))`;
   - trick family `[2..8]` and trick-slot actions `[9 + 3f + s]`: `fam_lp = log_softmax(trick_family(h))`
     over 12 families (7 standalone actions `[2..8]` + 5 slot families); for slot family `f`
     (actions `9+3f..11+3f`) `lp = fam_lp[7+f] + log_softmax(slot_scores[:, f])`;
   - `slot_scores[s][f] = slot_fc2(silu(slot_fc1([h | tok[1+s]])))` (6 outputs per slot:
     one per trick family `f`, index 5 = SelectGlass);
   - SelectGlass `[24..26]`: `log_softmax(slot_scores[:, 5])`;
   - discard `[27..41]`: `log_softmax(discard(h))`; fam rule `[42,43]`: `log_softmax(fam_rule(h))`;
   - shop `[44..47]`: `shop_dec = log_softmax(shop_decision(h))` over `[any buy, leave]`;
     offer score `k` = `offer_fc2(silu(offer_fc1([h | tok[4+k]])))`; buying `k` gets
     `shop_dec[0] + log_softmax(offer_scores)[k]`; leave gets `shop_dec[1]`.

Greedy action selection (`pukey_engine::select_greedy_action`): groups are `[0..8]` single
actions, 5 trick-slot triples `[9..23]`, `[24..43]` single actions, offers `[44..46]`, leave
`[47]`. The group with the largest summed probability wins; inside a group the highest log-prob
wins. `pukey_io.select_greedy_action` mirrors this.

Critic path (not needed for actor fine-tuning): `critic.trunk` → `value_fc1/silu/value_fc2` →
softmax expectation over `bin_centers`; `survival_fc1/silu/survival_fc2` → 3 logits →
sigmoid = `(v_round, p_clear, p_nd)`.

## Notes

- The Rust CPU code uses an approximate `exp` (`fast_exp_f32`, ~1–2 ulp) and f32 `mul_add`
  accumulations; the numpy port uses exact `exp` in float32. Measured max abs difference on
  legal log-probs over 40 real states: 2.9e-6; masked entries are exactly −1e9 in both.
  Exact ties (e.g. three equal 1/3 SelectGlass slots) can pick different actions.
- Verified in `tools/policy/test_pukey_io.py`: load → save is byte-identical to the original
  file (checksum `0x81cec3146fbe690f`), the saved copy plays seed 20000 exactly like
  `reference/pukey-ai/release-v9/model.pukey` (cleared, 99 rounds, 1177 turns, 8054 decisions),
  and `forward_actor` matches 6 embedded Rust golden states (max abs diff 2.4e-6).
