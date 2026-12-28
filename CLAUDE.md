# Estimation RL

An AI for the Estimation card game, trained by self-play, and a web table to play it on.
Current code is in `estimation/`. The 2019 files in the root (`env.py`, `functions.py`, `spaces.py`, `tests.py`, `example.py`) are history with known bugs: don't fix, import or extend them.

## Commands
- Setup: `pip install -r requirements-rl.txt pytest`
- Tests: `python -m pytest -q tests` (needs Node for the web engine check; root `tests.py` is the 2019 suite and isn't part of this)
- Speed: `python -m estimation.bench`

## Game rules
- `RULES.md` is the source of truth, and the numbers live in `estimation/rules.py`. Don't "correct" a rule from general knowledge of the game, because published versions disagree.
- Ahmed decides rule changes. Record the source of each one in `RULES.md`, or say it is our own reading.
- There are two engines: Python (`estimation/engine.py`, `rules.py`, `actions.py`, `bots.py`) and a JavaScript port in `web/index.html`. A rule, action or HeuristicBot change goes into both in the same pull request, and `tests/test_web_parity.py` must pass: it compares every legal move, bot move and score on the same deals.
- A rule change makes older checkpoints and saved web games invalid. Raise `RULESET` in the web table, and don't compare models trained under different rules.

## Actions and observations
- The 118 action ids are shared by both engines, saved games and models. Don't renumber them.
- To change the observation layout: bump `OBS_VERSION`, run `python tests/make_golden.py`, and update the table in `docs/ENV.md`. If the golden test fails and you didn't mean to change the layout, fix the code, not the fixture.
- Never put another seat's unplayed cards in an observation. A training-only critic that sees all hands must take them as a separate input.

## Training
- Deep Monte Carlo comes first, then PPO for comparison on the same compute budget.
- A hand's score reaches all four seats when the hand ends. Every decision must get its own hand's result, including hands that span two batches: keep one `TransitionRecorder` for the whole run and use `take_finished()`.
- Compare players with `arena.compare` (same deals, every seat rotation), and report the number of games and the margin of error with any claim that a model is stronger.
- Save the commit, `OBS_VERSION`, seed and settings with each checkpoint. `runs/` and `checkpoints/` stay out of git.
- Time a short run and give its cost before starting a long or paid one.

## Git
We follow git flow.
- `main` holds releases only. `develop` is where finished work comes together, and pull requests target it by default.
- `feature/<name>` branches from `develop` and merges back into it. Branches named `claude/...`, which cloud sessions create, count as features.
- `release/<version>` branches from `develop`, takes only fixes, then merges into both `main` and `develop`. Tag the merge on `main` as `v<major>.<minor>.<patch>`.
- `hotfix/<version>` branches from `main`, then merges into both `main` and `develop`, with a new tag.
- Never commit straight to `main` or `develop`. Open a pull request, wait for the tests, use a merge commit rather than a squash, then delete the branch.
- Don't stack work on unmerged branches.
- Nothing lives only in a chat, a published page or one laptop. Change the web table in `web/index.html` first, then publish it.
