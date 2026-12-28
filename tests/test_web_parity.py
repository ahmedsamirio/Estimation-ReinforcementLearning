"""The web table's JavaScript engine must match the Python engine exactly.

If this fails after a rule change, make the same change in web/index.html.
"""

import json
import os
import pathlib
import random
import shutil
import subprocess

import pytest

from estimation import actions as A
from estimation.bots import HeuristicBot
from estimation.engine import Game

HERE = pathlib.Path(__file__).parent
PAGE = HERE.parent / "web" / "index.html"
N_GAMES = 60


def record_game(seed, seen):
    """One full game with every decision's legal actions and HeuristicBot choice.

    A third of the games are pure HeuristicBot. The rest mix in random moves
    and extra passes, so hands everybody passes and Super Calls come up too.
    """
    rng = random.Random(seed)
    bot = HeuristicBot()
    g = Game(seed=seed, dealer=seed % 4)
    deals, steps = [g.hand.initial_hands], []
    while not g.done:
        hand, seat = g.hand, g.current
        legal, choice = sorted(g.legal_actions()), bot.act(g.hand, g.current)
        r = rng.random()
        if seed % 3 == 0:
            action = choice
        elif hand.phase == "bidding" and r < 0.5:
            action = A.PASS
        else:
            action = choice if r < 0.6 else rng.choice(legal)
        seen["super_calls"] += hand.phase == "calling" and A.decode(action)[0] == "bid"
        steps.append([seat, legal, choice, action])
        g.step(action)
        if g.hand is not hand:
            deals.append(g.hand.initial_hands)
    seen["passed_hands"] += g.passed_hands
    log = [[h["estimates"], h["tricks"], h["declarer"], h["trump"], h["multiplier"], h["scores"], h["passed"]] for h in g.hand_log]
    seen["big_risks"] += sum(any(h[5]) and abs(sum(h[0]) - 13) >= 8 for h in log)   # past Triple Risk
    seen["max_multiplier"] = max(seen["max_multiplier"], *(h[4] for h in log))
    return {"seed": seed, "dealer": seed % 4, "deals": deals, "steps": steps, "log": log, "totals": g.totals}


def test_web_engine_matches_python_engine():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("Node is needed to check the web engine")
        pytest.skip("needs Node")
    seen = {"super_calls": 0, "passed_hands": 0, "max_multiplier": 1, "big_risks": 0}
    games = [record_game(seed, seen) for seed in range(N_GAMES)]
    assert seen["super_calls"] and seen["big_risks"] and seen["passed_hands"] and seen["max_multiplier"] == 4, f"rare rules not covered: {seen}"
    out = subprocess.run([node, str(HERE / "web_parity.js"), str(PAGE)], input=json.dumps(games),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert int(out.stdout) == sum(len(g["steps"]) for g in games)
