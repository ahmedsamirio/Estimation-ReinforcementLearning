# Estimation RL

An AI for the Estimation card game, and a web table to play it on. Current code is in `estimation/` and `web/`. The 2019 files in the root (`env.py`, `functions.py`, `spaces.py`, `tests.py`, `example.py`) are kept as history: don't fix, import or extend them.

## Commands
- We use uv, not pip. Setup: `uv sync`, plus Node for the web engine check
- Tests: `uv run pytest -q` (not the root `tests.py`, which is the 2019 suite)
- Dependencies: `uv add <package>`, or `uv add --dev <package>` for ones only development and tests need. Commit `pyproject.toml` and `uv.lock` together; CI fails if they disagree.

## Game rules
- `RULES.md` is the source of truth, and the numbers live in `estimation/rules.py`. Don't "correct" a rule from general knowledge of the game, because published versions disagree.
- [Pocket Estimation](https://blog.pocketestimation.com/en-how-to-play-estimation/) is the source for the rules. When a rule needs clarifying or changing, follow it without asking Ahmed, and record the change and its source in `RULES.md`.
- Where Pocket Estimation says nothing, keep the current rule, and mark anything we had to interpret as our own reading in `RULES.md`.

## Two engines
- The Python engine (`engine.py`, `rules.py`, `actions.py`, `bots.py` in `estimation/`) has a JavaScript port in `web/index.html`. Change rules, actions or HeuristicBot in both, in the same pull request. `tests/test_web_parity.py` must pass.
- After a rule change, raise `RULESET` in `web/index.html` so games saved under the old rules aren't replayed.
- `web/index.html` is the source of the published web table. Change it here first, then publish it.

## Actions and observations
- Both engines, saved games and models share the action ids. Don't renumber them.
- To change the observation layout, bump `OBS_VERSION`, run `uv run python tests/make_golden.py` and update `docs/ENV.md`. If the golden test fails and you didn't mean to change the layout, fix the code, not the fixture.
- Never put another seat's unplayed cards in an observation.

## Git
We follow [git flow](https://nvie.com/posts/a-successful-git-branching-model/), with `main` in place of `master`.

| Branch | Starts from | Merges into | For |
|---|---|---|---|
| `main` | | | Released versions only; every merge is a release and gets a tag |
| `develop` | | | Finished work for the next release |
| `feature/<name>` | `develop` | `develop` | One piece of work |
| `release/<version>` | `develop` | `main` and `develop` | Preparing a release: bug fixes and release details, no new features |
| `hotfix/<version>` | `main` | `main` and `develop` | An urgent fix to a released version |

- While a release branch is open, merge a hotfix into `main` and that release branch instead of `develop`.
- Tag the merge commit on `main` with the version, such as `1.2.0`.
- Always merge with a merge commit (`--no-ff`), never a squash or rebase, then delete the branch.
- Changes reach `main` and `develop` only by pull request, once the tests pass.
- `claude/<name>` branches, which cloud sessions create, are feature branches.
