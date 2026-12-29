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
- Ours: the split into one bidding and one playing network, the reward against the table's average, the inputs, the facts about each card, and `--must-open`. The bidding network gives one value per action instead of taking the action as an input.

## First trials (2026-12-28)
Short runs on the 4-core cloud machine, in points per hand against three `HeuristicBot`s with the 95% margin:

| Playing network | Minutes | Hands | Result |
|---|---|---|---|
| One value per card, first version | 9 | 134,000 | −10.6 ± 0.5 |
| Same, with one input per call value and `--must-open 0.5` | 8 | 57,000 | −9.5 ± 0.8 |
| Same, all cores | 14 | 247,000 | −9.4 ± 0.6 |
| Card as an input, with facts about the card | 7.5 | 152,000 | +0.9 ± 0.9 (between +0.8 and +2.3 from minute 2.5 on) |

- **Card play was the problem.** With the first design, the trained playing network did no better than random cards when the rule-based bot did its bidding (−7.6 ± 1.1, random −6.4 ± 1.2). It had to learn each of the 52 cards separately from a result that mostly depends on other things. Adding the facts or treating suits alike did not fix that on its own.
- **The fix has two parts, tested together:** the card is an input, as in DouZero, and each card comes with facts the player could work out, such as whether it takes the trick as it stands and how many unseen cards beat it. With it, the same test gives +1.7 ± 1.2.
- **Bidding is now the weaker part.** With the rule-based bot playing its cards, the bidding network scores −3.1 ± 1.2.
- **Passing everything.** While the networks play badly, bidding loses points and passing costs nothing, so they learned to pass every auction hand and stopped learning from them. `--must-open` keeps auction hands coming in training.

## First hour-long run (2026-12-28): passes the mark
1.18 million hands in 60 minutes on 4 cores, with the default settings. Checked afterwards on 1,000 deals it was not measured on during training:

| Check against three `HeuristicBot`s | Result |
|---|---|
| Single hands, 1,000 deals in every seat | +5.2 ± 0.6 points per hand |
| Full 18-hand games, 480 games | wins 54% (an equal player would win about 25%), +5.2 points per hand |
| Calls made | 59% (the bot makes about 53%) |

- The checks during training moved up and down: +2.6, +2.2, +3.6, +2.4 and +4.9 from minute 27 on. A single save can be a point or two better or worse than its neighbours.
- **Card play is strong, bidding is not.** With the rule-based bot bidding for it, the playing network scores +5.6 ± 1.1. With the rule-based bot playing its cards, the bidding network scores −1.5 ± 1.2. It wins the auction in only 8% of hands, where an equal share is 25%.

## Running it
```bash
uv sync --group train
uv run --group train python -m estimation.dmc --name first --minutes 60
uv run --group train python -m estimation.dmc --name first --minutes 60 --resume
```

`runs/<name>/latest.pt` holds the networks, `hands-<n>.pt` a copy of them at every check, and `log.jsonl` one line per check: hands played, points per hand against three `HeuristicBot`s with the 95% margin, and each network's typical error in points, and the share of training hands passed out and of calls made. `runs/` is not in git. A model only loads with the `OBS_VERSION` it was trained on.
