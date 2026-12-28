"""Pit players against each other over fixed deals and report average scores.

    uv run python -m estimation.arena --games 200

This is the same check a new model will have to pass before it replaces the
live one: same seeded deals, every seat rotation, average score per hand.
"""

import argparse
import time

from .bots import HeuristicBot, RandomBot
from .engine import Game
from .selfplay import choose


def play(players, seed, n_hands=18):
    """players: list of 4 bots (.act(hand, seat)) or PolicyPlayers. Returns final totals by seat."""
    g = Game(seed=seed, n_hands=n_hands)
    while not g.done:
        g.step(choose(players[g.current], g, g.current))
    return g.totals


def compare(make_a, make_b, games=100, n_hands=18, seed=0):
    """Player A in one seat, three copies of B elsewhere, over every rotation.

    Returns A's average score per hand minus B's, and A's win rate.
    """
    diff, wins, n = 0.0, 0, 0
    for g in range(games):
        for seat in range(4):
            players = [make_b(g * 4 + s) for s in range(4)]
            players[seat] = make_a(g * 4 + seat)
            totals = play(players, seed + g, n_hands)
            others = [t for s, t in enumerate(totals) if s != seat]
            diff += (totals[seat] - sum(others) / 3) / n_hands
            wins += totals[seat] == max(totals)
            n += 1
    return diff / n, wins / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    args = ap.parse_args()
    t = time.time()
    d, w = compare(lambda s: HeuristicBot(), lambda s: RandomBot(s), args.games)
    dt = time.time() - t
    print(f"HeuristicBot vs 3 RandomBots: +{d:.1f} points per hand over the table, wins {w:.0%} of games")
    print(f"{args.games * 4} full games in {dt:.1f}s ({args.games * 4 * 18 / dt:.0f} hands/s)")


if __name__ == "__main__":
    main()
