# Web table

`index.html` is the playable table (you against three HeuristicBots), published at https://claude.ai/artifact/6UGx9RtvFuMj1gT2Vcj27X. This file is the source: change it here first, then publish it.

The first `<script>` holds the JavaScript engine, a port of `estimation/engine.py`, `rules.py`, `actions.py` and the HeuristicBot. `tests/test_web_parity.py` replays the same games in both engines and compares every legal move, bot choice and score. It needs Node.
