"""Regenerate tests/fixtures/obs_golden.json (run from the repo root).

The fixture pins the exact observation vectors and legal actions for a few
seeded hands played by HeuristicBot, so a JavaScript encoder can be checked
against Python value by value. Only regenerate when you mean to change the
observation layout, and bump OBS_VERSION when you do.
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from estimation.bots import HeuristicBot  # noqa: E402
from estimation.engine import Game  # noqa: E402
from estimation.observation import OBS_SIZE, OBS_VERSION, SECTIONS, encode  # noqa: E402
from estimation.selfplay import legal_mask  # noqa: E402

CASES = [dict(seed=1, n_hands=1, dealer=2, start_hand=0),
         dict(seed=7, n_hands=1, dealer=0, start_hand=13),
         dict(seed=21, n_hands=2, dealer=1, start_hand=4)]


def main():
    out = {"obs_version": OBS_VERSION, "obs_size": OBS_SIZE, "sections": [list(s) for s in SECTIONS], "cases": []}
    bot = HeuristicBot()
    for c in CASES:
        g = Game(**c)
        steps = []
        while not g.done:
            seat = g.current
            v = encode(g, seat)
            nz = np.flatnonzero(v)
            a = bot.act(g.hand, seat)
            steps.append({"seat": seat, "idx": nz.tolist(), "val": [round(float(x), 6) for x in v[nz]],
                          "legal": np.flatnonzero(legal_mask(g)).tolist(), "action": a})
            g.step(a)
        out["cases"].append({**c, "steps": steps, "totals": g.totals})
    path = pathlib.Path(__file__).parent / "fixtures" / "obs_golden.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size // 1024} KB, {sum(len(c['steps']) for c in out['cases'])} steps)")


if __name__ == "__main__":
    main()
