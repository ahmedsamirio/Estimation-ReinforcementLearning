"""Speed check for the engine and the training environments (one CPU core).

    uv run python -m estimation.bench            # about a minute
    uv run python -m estimation.bench --quick

Actions come from a masked uniform-random policy computed with numpy, so
the numbers are the environment's own cost, without any neural network.
"""

import argparse
import time

import numpy as np

from .arena import play
from .bots import HeuristicBot, RandomBot
from .engine import Game
from .selfplay import SelfPlayVecEnv

HANDS_PER_GAME = 18


def masked_random(rng, mask):
    return np.argmax(np.where(mask, rng.random(mask.shape), -1.0), axis=1)


def bench_engine(seconds):
    import random
    rng = random.Random(0)
    hands, steps, t0 = 0, 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        g = Game(seed=rng.random(), n_hands=1)
        while not g.done:
            g.step(rng.choice(g.legal_actions()))
            steps += 1
        hands += 1
    dt = time.perf_counter() - t0
    return {"hands/s": hands / dt, "steps/s": steps / dt}


def bench_vec(seconds, num_envs=256, n_hands=1, seating=None, start_hand=0):
    env = SelfPlayVecEnv(num_envs=num_envs, n_hands=n_hands, start_hand=start_hand, seating=seating, seed=0)
    rng = np.random.default_rng(0)
    obs, mask, seat, pid = env.reset()
    steps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        obs, mask, seat, pid, rewards, dones, infos = env.step(masked_random(rng, mask))
        steps += num_envs
    dt = time.perf_counter() - t0
    hands = env.hands_played / dt
    return {"decisions/s": steps / dt, "hands/s": hands, "games/s": hands / HANDS_PER_GAME}


def bench_arena(seconds, players):
    games, t0, seed = 0, time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        play(players(seed), seed)
        games += 1
        seed += 1
    dt = time.perf_counter() - t0
    return {"games/s": games / dt, "hands/s": games * HANDS_PER_GAME / dt}


def bench_pz(seconds):
    from .pz_env import raw_env
    e = raw_env(n_hands=1)
    rng = np.random.default_rng(0)
    hands, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        e.reset(seed=hands)
        while not all(e.terminations.values()):
            m = e.observe(e.agent_selection)["action_mask"]
            e.step(int(rng.choice(np.flatnonzero(m))))
        hands += 1
    dt = time.perf_counter() - t0
    return {"hands/s": hands / dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    s = 3.0 if args.quick else 10.0

    def vs_bots(rng, i):
        seats = [HeuristicBot(), HeuristicBot(), HeuristicBot(), HeuristicBot()]
        seats[rng.randrange(4)] = 0
        return seats

    rows = [
        ("engine only, random moves, no observations", bench_engine(s)),
        ("vec env x256, self-play, single hands", bench_vec(s)),
        ("vec env x256, self-play, random start hand", bench_vec(s, start_hand="random")),
        ("vec env x256, self-play, full 18-hand games", bench_vec(s, n_hands=18)),
        ("vec env x256, learner vs 3 HeuristicBots", bench_vec(s, seating=vs_bots)),
        ("arena, HeuristicBot vs 3 RandomBots", bench_arena(s, lambda g: [HeuristicBot()] + [RandomBot(g * 4 + k) for k in range(3)])),
        ("arena, 4 HeuristicBots", bench_arena(s, lambda g: [HeuristicBot() for _ in range(4)])),
    ]
    try:
        rows.append(("PettingZoo AEC env, single hands", bench_pz(s)))
    except ImportError:
        pass
    for name, r in rows:
        print(f"{name:48s} " + "  ".join(f"{v:9,.0f} {k}" for k, v in r.items()))


if __name__ == "__main__":
    main()
