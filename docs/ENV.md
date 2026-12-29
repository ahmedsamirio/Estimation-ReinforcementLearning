# Training environment

The pieces that turn the v2 engine into something self-play can train on. The training plan and the trainer (`estimation/dmc.py`) are in [TRAINING.md](./TRAINING.md).

| Module | What it is | Needs |
|---|---|---|
| `estimation/selfplay.py` | `SelfPlayVecEnv`: N games stepped together, one decision per game per step, bots and past policies in any seat. `TransitionRecorder`: puts each hand's rewards on the right seat's actions. `PolicyPlayer`: lets a policy sit at an arena table. | numpy |
| `estimation/pz_env.py` | The same game as a PettingZoo AEC env (`env()` / `raw_env`), for tools that speak PettingZoo. Passes `pettingzoo.test.api_test`. | pettingzoo (in the dev group, so `uv sync` installs it) |
| `estimation/observation.py` | Per-seat observation, version 4, 976 floats. | numpy |
| `estimation/bench.py` | Speed check: `uv run python -m estimation.bench`. | |

## Why this shape

Estimation is turn based, so there is never more than one seat to act. That makes it an AEC game in PettingZoo terms, and `pz_env` is there for compatibility. For training, though, the useful unit is "one decision per game": with one shared policy in all four seats, every step of `SelfPlayVecEnv` is a single batched forward pass over N games, whichever seat is acting in each. That is the loop masked PPO wants, and it needs nothing beyond numpy.

The awkward part of turn-based multi-agent PPO is credit: a seat's score lands on the step that ends the hand, which is usually another seat's move. The env reports rewards for all four seats on every step (`rewards[i, seat]`), and `TransitionRecorder` adds each to that seat's most recent action and marks the last action of every seat `done` when the episode ends. GAE then runs per (game, seat) trajectory.

For a league, `seating` gives each seat a controller: an int is a policy id handled by the caller (0 = learner, 1.. = frozen past versions), a bot (`RandomBot`, `HeuristicBot`) is played inside the env. The env returns the acting seat's policy id, so the trainer can batch the forward pass per policy.

## Actions (118 ids)

| Ids | Action | Phase |
|---|---|---|
| 0 | Pass | Dash Calls, bidding |
| 1 | Dash Call | Dash Calls |
| 2–51 | Bid n of suit s: `2 + (n - 4) * 5 + s`, n 4..13, s C, D, H, S, NT = 0..4 | bidding; in speed hands, a Super Call (n 8 or more) while calling |
| 52–65 | Call k: `52 + k`, k 0..13 | calling |
| 66–117 | Play card c: `66 + c` | playing |

A card is `suit * 13 + rank`, suits C, D, H, S = 0..3, ranks 2..A = 0..12. The mask is the engine's `legal_actions()`, so it covers follow-suit, the two-players-on-zero limit, the auction's minimum raise, the call cap and the last caller's "can't make 13" rule. Mixing phases in one head is fine because the mask always confines a decision to one phase's range.

## Observation (version 4, 976 floats)

Everything is from the acting seat's point of view. Other seats are relative: r = (seat − me) mod 4, so 0 is me, 1 plays after me, 2 is across, 3 plays before me. Nothing hidden is encoded: other seats' cards appear only once played (tests shuffle every unseen card between the other seats and check the vector doesn't change).

| Index | Section | Size | Meaning |
|---|---|---|---|
| 0–51 | hand | 52 | my cards |
| 52–259 | played_by | 208 | cards each relative seat has played this hand (current trick included), r * 52 + card |
| 260–467 | trick | 208 | cards on the table now, r * 52 + card |
| 468–471 | phase | 4 | Dash Calls, bidding, calling, playing |
| 472–477 | trump | 6 | C, D, H, S, NT, not chosen yet |
| 478–482 | led | 5 | led suit C, D, H, S, or none |
| 483–486 | bid_number | 4 | latest bid (or Super Call) number / 13, kept after a pass |
| 487–506 | bid_suit | 20 | r * 5 + suit |
| 507–522 | bid_kind | 16 | r * 4 + flags (nothing yet, passed, dash, has bid); passed and has bid can both be 1 |
| 523–526 | estimate | 4 | call / 13, 0 if not called |
| 527–530 | has_called | 4 | |
| 531–534 | tricks | 4 | tricks won / 13 |
| 535–538 | declarer | 4 | |
| 539–542 | last_caller | 4 | |
| 543–546 | to_play | 4 | seat to act |
| 547–562 | voids | 16 | r * 4 + suit, shown by not following |
| 563–566 | totals | 4 | game score / 100 |
| 567 | hand_index | 1 | hand number 0..17 / 18 |
| 568 | speed | 1 | 1 in speed hands |
| 569 | multiplier | 1 | log2(Sa'aydeh multiplier) / 4 |
| 570 | total_called | 1 | sum of calls so far / 13 |
| 571–574 | first | 4 | seat that acts first in the hand; replaced dealer in v3 |
| 575–578 | need | 4 | (call − tricks won) / 13 for seats that have called; new in v2 |
| 579 | call_cap | 1 | declarer's number / 13, or 1 in speed hands; new in v2 |
| 580–779 | bids_made | 200 | every bid or Super Call so far, r * 50 + (bid action id − 2); bids only go up, so this also gives their order; new in v4 |
| 780–783 | passed_at | 4 | when each seat passed: (highest bid's action id − 1) / 50 at that moment, 0 if there was no bid or it hasn't passed; new in v4 |
| 784–835 | trick_of | 52 | number of the trick each card was played in (1..13) / 13, 0 if not played; new in v4 |
| 836–887 | leaders | 52 | trick * 4 + r for who led it, current trick included; new in v4 |
| 888–943 | call_is | 56 | r * 14 + call, for seats that have called; new in v4 |
| 944–975 | need_is | 32 | r * 8 + (0 over the call, 1..6 still needs 0..5, 7 needs 6 or more); new in v4 |

Version 4 adds the order of the bidding and of play. With `trick_of`, `leaders` and `played_by`, every trick can be rebuilt card by card. `call_is` and `need_is` repeat `estimate` and `need` with one input per value: in a test on 12,000 hands, the playing network explained 43% of the result with two cards left, against 15% without them.

Version 3 follows the Jawaker and Pocket Estimation rules: `phase` gained the Dash Call round, `bid_kind` became flags so a passed seat keeps showing its last bid, and `dealer` became `first`, because the previous declarer now acts first.

Version 2 changes from the engine-v2 branch: added `dealer`, `need` and `call_cap`; `multiplier` is now log2 / 4 instead of the raw multiplier; `hand_index` is divided by the game length (18) rather than the episode length.

### Rebuilding it in JavaScript

The table page's JS engine (`web/index.html`) matches the Python engine move for move, which `tests/test_web_parity.py` checks. To run an exported policy in the browser, port `encode()` section by section in the order above. `tests/fixtures/obs_golden.json` holds, for three seeded cases played by HeuristicBot (a bidding hand, a speed hand, and two hands from the middle of a game), the non-zero indices and values of every observation and the legal actions at every step, so a JS test can compare value by value. If the layout ever changes, bump `OBS_VERSION` and run `uv run python tests/make_golden.py`.

## Rewards

`hand_rewards(scores, mode, scale)`, given at the end of each hand to all four seats:

- `relative` (default): my hand score minus the average of the other three. Zero-sum, and the same number the arena reports, so it trains for beating the table rather than for big swings everyone shares.
- `score`: my hand score as the game counts it (Sa'aydeh multiplier included).

Hand scores spread wide: with random play in full games, Sa'aydeh multiplier included, a seat's per-hand score has a standard deviation of about 42, and the 1st to 99th percentile runs from about −168 to +140. `reward_scale=1/20` is a sensible start.

## Episodes

- `n_hands=1`: one hand per episode, the fastest signal. `start_hand="random"` samples the hand number so speed hands (14 to 18) are trained too; otherwise every episode is hand 1.
- `n_hands=18`: full games, where totals and the Sa'aydeh multiplier carry across hands.
- The dealer is random per episode. A hand where everyone passes ends with a reward of 0 for all four seats and counts as one of the episode's hands.

## Sketch of a PPO training loop

The trainer we have uses Deep Monte Carlo instead (`estimation/dmc.py`).

```python
env = SelfPlayVecEnv(num_envs=256, n_hands=1, start_hand="random", reward_scale=1 / 20, seed=0)
obs, mask, seat, pid = env.reset()
rec = TransitionRecorder(env.num_envs)
for _ in range(rollout_len):
    logits = policy(obs)                                # [N, 118]
    logits[~mask] = -inf                                # masked softmax
    action, logp, value = sample(logits), ..., critic(obs)
    rec.add(obs, mask, seat, pid, action, extras={"logp": logp, "value": value})
    obs, mask, seat, pid, rewards, dones, infos = env.step(action)
    rec.reward(rewards, dones)
batch = rec.take_finished()                             # per (game, seat): GAE, then PPO update
```

Keep the same recorder for the whole run and call `take_finished()` after each rollout. It returns finished episodes and holds back the ones still in progress until their result is in. With a new recorder per rollout, 22% of decisions at 128 steps (single-hand games) never got their hand's result.

Evaluate a checkpoint with `arena.compare(lambda s: PolicyPlayer(fn), lambda s: HeuristicBot(), games=...)`, which plays fixed deals over every seat rotation.

## Speed

`uv run python -m estimation.bench` on one core of the cloud machine this was built on (numbers moved by about ±20% between runs):

| Setup | Throughput |
|---|---|
| Engine only, random moves, no observations | ~3,800 hands/s |
| `SelfPlayVecEnv` x256, single hands | ~34,000 decisions/s, ~560 hands/s (~31 full-game equivalents/s) |
| `SelfPlayVecEnv` x256, full 18-hand games | ~38,000 decisions/s, ~36 games/s |
| `SelfPlayVecEnv` x256, learner vs 3 HeuristicBots | ~11,000 learner decisions/s, ~770 hands/s |
| Arena, HeuristicBot vs 3 RandomBots | ~150 games/s |
| PettingZoo AEC env | ~400 hands/s |

A hand is about 60 decisions. Encoding the observation (~13 µs) costs more than the engine step, so the env side runs near 35k decisions a second per core; running one env per process scales that with cores.
