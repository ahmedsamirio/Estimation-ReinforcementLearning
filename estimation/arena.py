"""Pit players against each other over fixed deals and report average scores.

    uv run python -m estimation.arena --games 200

This is the same check a new model will have to pass before it replaces the
live one: same seeded deals, every seat rotation, average score per hand.
"""

import argparse
import math
import time

import numpy as np

from .bots import HeuristicBot, RandomBot
from .engine import Game
from .observation import OBS_SIZE, encode
from .rules import DEFAULT_RULES
from .selfplay import N_ACTIONS, choose, hand_rewards, legal_mask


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


def compare_hands(policy, opponent, deals=1000, seed=1_000_000):
    """A batched policy against three copies of a bot, on single hands.

    policy(obs [N, OBS_SIZE], mask [N, 118]) returns N actions. Every deal is
    played four times, with the policy in each seat once, and the deals run
    through all 18 hand numbers. Returns the policy's average points per hand
    over the table, and the 95% margin of error. A policy that plays exactly
    like the bot scores 0.
    """
    games = [Game(seed=seed + d, n_hands=1, start_hand=d % DEFAULT_RULES.n_hands, dealer=d // 18 % 4)
             for d in range(deals) for _ in range(4)]
    result = np.zeros(len(games))
    live = list(range(len(games)))
    while live:
        waiting = []
        for i in live:
            g, seat = games[i], i % 4
            while not g.done and g.current != seat:
                _step(g, opponent.act(g.hand, g.current), seat, result, i)
            if not g.done:
                waiting.append(i)
        if waiting:
            obs = np.zeros((len(waiting), OBS_SIZE), dtype=np.float32)
            mask = np.zeros((len(waiting), N_ACTIONS), dtype=bool)
            for k, i in enumerate(waiting):
                encode(games[i], i % 4, out=obs[k])
                legal_mask(games[i], out=mask[k])
            for i, a in zip(waiting, policy(obs, mask)):
                _step(games[i], int(a), i % 4, result, i)
        live = [i for i in waiting if not games[i].done]
    per_deal = result.reshape(deals, 4).mean(axis=1)     # the four seats of a deal are not independent
    return float(per_deal.mean()), float(1.96 * per_deal.std(ddof=1) / math.sqrt(deals))


def _step(game, action, seat, result, i):
    scores = game.step(action)
    if scores is not None:
        result[i] = hand_rewards(scores)[seat]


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
