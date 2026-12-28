# Training plan

Agreed with Ahmed on 2026-12-28. Start with the simplest published method that fits, measure it, then improve one thing at a time.

## First version
1. **Two networks.** One makes every bidding decision (Dash Calls, the auction, calls, Super Calls), the other plays the cards.
2. **What they see.** The bidding network sees its own cards and the order of the bidding. The playing network sees that plus the order of play. Both get it as plain inputs (`docs/ENV.md`, version 4).
3. **Self-play with Deep Monte Carlo.** Both networks train together, and one copy of them plays all four seats.
4. **Reward.** The hand's points minus the average of the other three. Every move of the hand gets the full result.
5. **Exploration.** 5% random moves in bidding and 1% in card play. More in bidding, because a hand has few bidding decisions. These two numbers are starting guesses. In training only, the last seat is also stopped from passing a hand out half the time (`--must-open`), for the reason under "First trials".
6. **Pass mark.** It clearly beats three `HeuristicBot`s over 1,000 deals: the average is above 0 by more than the margin of error.
7. **Then compare**, with everything else equal: a run without the order of play (`--no-play-order`), and a run with DQN (not built yet).

Neither network gets the game score, the hand number or the doubling. They can't change the best move while the reward is points per hand. They come back when the goal becomes winning the whole game.

## What comes from where
- Deep Monte Carlo, and training every move on the final result: [DouZero](https://arxiv.org/abs/2106.06135) (Zha et al., 2021), for the card game DouDizhu.
- Ours: the split into one bidding and one playing network, the reward against the table's average, the inputs, and giving one value per action instead of feeding the action in. DouZero needs the latter because it has thousands of card combinations; Estimation has 118 actions.

## First trials (2026-12-28)
Each ran about 8 minutes on the 4-core cloud machine, in points per hand against three `HeuristicBot`s:

| Run | Hands | Before | After |
|---|---|---|---|
| First version | 134,000 | −25.5 ± 0.9 | −10.6 ± 0.5 |
| With `--must-open 0.5` and one input per call value | 57,000 | −23.3 ± 1.2 | −9.5 ± 0.8 |
| With `--must-open 1` and the same inputs | 46,000 | −23.3 ± 1.2 | −9.2 ± 0.8 |

The last two shared the machine, so they played fewer hands. All three stopped improving after about 3 minutes, and the last two are not clearly different from the first.

- **Passing everything.** While the networks play badly, bidding loses points and passing costs nothing, so they learned to pass every auction hand and stopped learning from them. `--must-open` keeps auction hands coming in training. On their own, the trained networks still pass out most auction hands.
- **Calls barely depend on the cards yet.** Most calls are 2 to 4, and about a quarter are made. The likely reason is too few hands, which a longer and faster run would show.

## Running it
```bash
uv sync --group train
uv run --group train python -m estimation.dmc --name first --minutes 60
uv run --group train python -m estimation.dmc --name first --minutes 60 --resume
```

`runs/<name>/latest.pt` holds the networks and `log.jsonl` one line per check: hands played, points per hand against three `HeuristicBot`s with the 95% margin, and each network's typical error in points, and the share of training hands passed out and of calls made. `runs/` is not in git. A model only loads with the `OBS_VERSION` it was trained on.
