"""Tests for the self-play training environment (selfplay.py, pz_env.py)."""

import json
import pathlib
import random

import numpy as np
import pytest

from estimation import actions as A
from estimation.arena import compare, compare_hands
from estimation.bots import HeuristicBot, RandomBot
from estimation.engine import BIDDING, CALLING, DASHING, PLAYING, Game
from estimation.observation import OBS_SIZE, OBS_VERSION, OFFSETS, encode
from estimation.selfplay import (PolicyPlayer, SelfPlayVecEnv, TransitionRecorder, choose, hand_rewards,
                                 legal_mask, random_masked_policy)

GOLDEN = pathlib.Path(__file__).parent / "fixtures" / "obs_golden.json"
PHASE_RANGE = {DASHING: (A.PASS, A.DASH + 1), BIDDING: (A.PASS, A.CALL_OFFSET),
               CALLING: (A.BID_OFFSET, A.PLAY_OFFSET),   # bid ids are Super Calls
               PLAYING: (A.PLAY_OFFSET, A.N_ACTIONS)}


def pick(rng, mask):
    return rng.choice(np.flatnonzero(mask), axis=-1)


def run_random(env, steps, seed=0):
    rng = np.random.default_rng(seed)
    obs, mask, seat, pid = env.reset(seed=seed)
    out = []
    for _ in range(steps):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        nxt = env.step(acts)
        out.append((obs, mask, seat, pid, acts) + nxt[4:])
        obs, mask, seat, pid = nxt[:4]
    return out


# ---------------------------------------------------------------- masks and phases
def test_masks_match_engine_and_phase_ranges_over_full_games():
    rng = random.Random(3)
    for g_seed in range(15):
        g = Game(seed=g_seed)
        while not g.done:
            m = legal_mask(g)
            legal = g.legal_actions()
            assert m.any() and sorted(np.flatnonzero(m).tolist()) == sorted(legal)
            lo, hi = PHASE_RANGE[g.hand.phase]
            assert all(lo <= a < hi for a in legal)
            if g.hand.phase == CALLING and not g.hand.speed:
                assert min(legal) >= A.CALL_OFFSET
            obs = encode(g, g.current)
            ph = obs[OFFSETS["phase"][0]:OFFSETS["phase"][1]]
            assert ph.sum() == 1 and ph[[DASHING, BIDDING, CALLING, PLAYING].index(g.hand.phase)] == 1
            g.step(rng.choice(legal))


def test_vec_env_rejects_illegal_actions():
    env = SelfPlayVecEnv(num_envs=2, seed=0)
    obs, mask, seat, pid = env.reset()
    bad = np.array([np.flatnonzero(~mask[0])[0], np.flatnonzero(mask[1])[0]])
    with pytest.raises(ValueError):
        env.step(bad)


# ---------------------------------------------------------------- hidden information
def test_observation_never_depends_on_other_seats_hidden_cards():
    """Shuffle every card the viewer can't see between the other three seats
    (keeping hand sizes): the viewer's observation must not change."""
    rng = random.Random(7)
    checked = 0
    for g_seed in range(10):
        g = Game(seed=g_seed, n_hands=2)
        while not g.done:
            h = g.hand
            for viewer in range(4):
                before = encode(g, viewer)
                others = [s for s in range(4) if s != viewer]
                saved = [list(h.hands[s]) for s in range(4)]
                pool = [c for s in others for c in h.hands[s]]
                rng.shuffle(pool)
                k = 0
                for s in others:
                    n = len(h.hands[s])
                    h.hands[s] = sorted(pool[k:k + n])
                    k += n
                after = encode(g, viewer)
                for s in range(4):
                    h.hands[s] = saved[s]
                assert np.array_equal(before, after)
                checked += 1
            g.step(rng.choice(g.legal_actions()))
    assert checked > 1000


def test_observation_is_relative_to_the_viewer():
    g = Game(seed=1)
    while g.hand.phase in (DASHING, BIDDING):
        g.step(HeuristicBot().act(g.hand, g.current))
    h = g.hand
    a, b = OFFSETS["declarer"]
    for viewer in range(4):
        v = encode(g, viewer)
        assert v[a + (h.declarer - viewer) % 4] == 1 and v[a:b].sum() == 1
        hand_part = v[OFFSETS["hand"][0]:OFFSETS["hand"][1]]
        assert sorted(np.flatnonzero(hand_part).tolist()) == sorted(h.hands[viewer])


def test_observation_gives_the_order_of_bidding_and_of_play():
    """Rebuild who bid what, when each seat passed, and every trick from the vector alone."""
    rng = random.Random(5)
    raised = 0
    for g_seed in range(30):
        g = Game(seed=g_seed, n_hands=1, start_hand=g_seed % 18)
        bids, high, passed = [], 0, {}
        while not g.done:
            h, seat = g.hand, g.current
            v = encode(g, seat)
            part = {k: v[a:b] for k, (a, b) in OFFSETS.items()}
            seen = sorted((int(i) % 50, (int(i) // 50 + seat) % 4) for i in np.flatnonzero(part["bids_made"]))
            assert seen == bids                                      # ascending, so also in the order they were made
            for s in range(4):
                assert part["passed_at"][(s - seat) % 4] == pytest.approx(passed.get(s, 0) / 50)
            tricks = [(leader, cards) for leader, cards, _ in h.tricks] + ([(h.leader, h.trick)] if h.leader is not None else [])
            leaders = part["leaders"].reshape(13, 4)
            assert leaders.sum() == len(tricks)
            for t, (leader, cards) in enumerate(tricks):
                assert leaders[t, (leader - seat) % 4] == 1
                got = {(s + seat) % 4: c for s in range(4) for c in range(52)
                       if part["played_by"][s * 52 + c] and round(part["trick_of"][c] * 13) == t + 1}
                assert got == dict(cards)
            phase = h.phase
            a = rng.choice(g.legal_actions()) if phase != BIDDING or rng.random() < 0.5 else g.legal_actions()[:2][-1]
            if A.BID_OFFSET <= a < A.CALL_OFFSET:
                raised += any(s == seat for _, s in bids)
                bids.append((a - A.BID_OFFSET, seat))
                high = a - A.BID_OFFSET + 1
            elif a == A.PASS and phase == BIDDING:
                passed[seat] = high
            g.step(a)
    assert raised


# ---------------------------------------------------------------- comparing players
def test_compare_hands_scores_a_bot_against_itself_as_zero():
    """Batched play has to put the results on the right seats and deals."""
    def first_legal(obs, mask):
        return mask.argmax(axis=1)

    class FirstLegal:
        def act(self, hand, seat):
            return min(hand.legal_actions())
    assert compare_hands(first_legal, FirstLegal(), deals=40)[0] == pytest.approx(0, abs=1e-6)
    mean, margin = compare_hands(first_legal, HeuristicBot(), deals=40)
    assert mean + margin < 0


# ---------------------------------------------------------------- rewards
@pytest.mark.parametrize("n_hands", [1, 18])
def test_score_rewards_add_up_to_game_totals(n_hands):
    env = SelfPlayVecEnv(num_envs=4, n_hands=n_hands, reward="score", seed=11)
    acc = np.zeros((4, 4))
    finished = 0
    for (*_, rewards, dones, infos) in run_random(env, 3000 if n_hands == 18 else 600, seed=5):
        acc += rewards
        for i in np.flatnonzero(dones):
            assert np.allclose(acc[i], infos[i]["totals"])
            assert np.allclose(infos[i]["returns"], infos[i]["totals"])
            assert len(infos[i]["hand_log"]) == n_hands
            acc[i] = 0
            finished += 1
    assert finished >= 4


def test_relative_rewards_are_zero_sum():
    scores = [30, -12, 23, 0]
    r = hand_rewards(scores, "relative")
    assert abs(r.sum()) < 1e-5
    assert np.isclose(r[0], 30 - (-12 + 23 + 0) / 3)
    assert np.allclose(hand_rewards(scores, "score", 0.1), np.array(scores) * 0.1)
    env = SelfPlayVecEnv(num_envs=8, seed=2)
    for (*_, rewards, dones, infos) in run_random(env, 400, seed=1):
        assert np.allclose(rewards.sum(axis=1), 0, atol=1e-4)


def test_recorder_puts_every_reward_on_the_right_seat():
    n = 6
    env = SelfPlayVecEnv(num_envs=n, n_hands=2, reward="score", seed=4)
    rec = TransitionRecorder(n)
    rng = np.random.default_rng(0)
    obs, mask, seat, pid = env.reset()
    finals = {}
    episode = np.zeros(n, dtype=int)
    for _ in range(600):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        rec.add(obs, mask, seat, pid, acts)
        obs, mask, seat, pid, rewards, dones, infos = env.step(acts)
        rec.reward(rewards, dones)
        for i in np.flatnonzero(dones):
            finals[(i, episode[i])] = infos[i]["totals"]
            episode[i] += 1
    trajs = rec.trajectories()
    seen = 0
    for t in trajs:
        key = (t[0]["env"], t[0]["episode"])
        if key not in finals:
            continue
        seat_ = t[0]["seat"]
        assert all(r["seat"] == seat_ for r in t)
        assert t[-1]["done"] and not any(r["done"] for r in t[:-1])
        assert np.isclose(sum(r["reward"] for r in t), finals[key][seat_])
        # only the last action of each hand gets a reward
        assert sum(r["reward"] != 0 for r in t) <= 2
        seen += 1
    assert seen >= 4 * len(finals) - 4 and len(finals) >= n


@pytest.mark.parametrize("n_hands", [1, 2])
def test_take_finished_loses_nothing_between_batches(n_hands):
    n, batch, batches = 8, 25, 40   # batches much shorter than a hand
    env = SelfPlayVecEnv(num_envs=n, n_hands=n_hands, reward="score", seed=5)
    rec = TransitionRecorder(n)
    rng = np.random.default_rng(0)
    obs, mask, seat, pid = env.reset()
    finals, episode, taken = {}, np.zeros(n, dtype=int), {}
    for _ in range(batches):
        for _ in range(batch):
            acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
            rec.add(obs, mask, seat, pid, acts)
            obs, mask, seat, pid, rewards, dones, infos = env.step(acts)
            rec.reward(rewards, dones)
            for i in np.flatnonzero(dones):
                finals[(i, episode[i])] = infos[i]["totals"]
                episode[i] += 1
        for t in rec.take_finished():
            key = (t[0]["env"], t[0]["episode"], t[0]["seat"])
            assert key not in taken
            taken[key] = t
    assert len(finals) > n and set(taken) == {(i, e, s) for i, e in finals for s in range(4)}
    for (i, e, s), t in taken.items():
        assert t[-1]["done"] and not any(r["done"] for r in t[:-1])
        assert np.isclose(sum(r["reward"] for r in t), finals[(i, e)][s])
    assert sum(map(len, taken.values())) + len(rec.rows) == n * batch * batches


# ---------------------------------------------------------------- reset, seeding, start hands
def test_vec_env_is_deterministic_with_a_seed():
    def trace():
        env = SelfPlayVecEnv(num_envs=3, n_hands=1, start_hand="random", seed=99)
        return [(o.sum(), a.tolist(), r.sum()) for (o, m, s, p, a, r, d, i) in run_random(env, 200, seed=8)]
    assert trace() == trace()


def test_random_start_hands_cover_speed_hands():
    env = SelfPlayVecEnv(num_envs=32, n_hands=1, start_hand="random", seed=0)
    env.reset()
    starts = {s.game.hand.hand_index for s in env.slots}
    speed = [s.game.hand for s in env.slots if s.game.hand.speed]
    assert len(starts) > 8 and speed
    for h in speed:
        assert h.phase == CALLING and h.trump is not None
    env14 = SelfPlayVecEnv(num_envs=4, n_hands=5, start_hand=13, seed=0)
    obs, mask, *_ = env14.reset()
    assert all(s.game.hand.speed for s in env14.slots)
    assert mask[:, A.CALL_OFFSET:A.PLAY_OFFSET].any(axis=1).all() and not mask[:, :A.BID_OFFSET].any()
    with pytest.raises(ValueError):
        SelfPlayVecEnv(n_hands=5, start_hand=14)


def test_game_start_hand_keeps_full_game_behaviour():
    g = Game(seed=5)
    assert g.start_hand == 0 and g.hand_index == 0
    g2 = Game(seed=5, n_hands=2, start_hand=16)
    rng = random.Random(0)
    while not g2.done:
        g2.step(rng.choice(g2.legal_actions()))
    assert [h["hand"] for h in g2.hand_log] == [16, 17]


# ---------------------------------------------------------------- bots as opponents and baselines
def test_bots_play_inside_the_env_and_only_learner_seats_come_back():
    def seating(rng, i):
        s = [HeuristicBot(), RandomBot(rng.random()), HeuristicBot(), HeuristicBot()]
        s[rng.randrange(4)] = 0
        return s
    env = SelfPlayVecEnv(num_envs=8, n_hands=1, reward="score", seating=seating, seed=3)
    obs, mask, seat, pid = env.reset()
    rng = np.random.default_rng(0)
    done_games = 0
    for _ in range(800):
        for i in range(8):
            assert env.slots[i].seating[seat[i]] == 0
        assert (pid == 0).all()
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        obs, mask, seat, pid, rewards, dones, infos = env.step(acts)
        for i in np.flatnonzero(dones):
            done_games += 1
    assert done_games > 50


def test_league_policy_ids_are_returned_for_batching():
    env = SelfPlayVecEnv(num_envs=4, seating=[0, 1, 0, 2], seed=0)
    obs, mask, seat, pid = env.reset()
    for _ in range(300):
        assert (pid == np.array([[0, 1, 0, 2][s] for s in seat])).all()
        acts = np.array([np.flatnonzero(m)[0] for m in mask])
        obs, mask, seat, pid, *_ = env.step(acts)


def test_baselines_heuristic_beats_random_and_policy_player_sits_at_the_table():
    d, w = compare(lambda s: HeuristicBot(), lambda s: RandomBot(s), games=10, n_hands=18)
    assert d > 20 and w > 0.7
    # a masked-random policy wrapped as a player should score like RandomBot
    rnd = lambda s: PolicyPlayer(random_masked_policy(np.random.default_rng(s)))
    d2, w2 = compare(lambda s: HeuristicBot(), rnd, games=10, n_hands=18)
    assert d2 > 20 and w2 > 0.7
    g = Game(seed=0)
    p = PolicyPlayer(lambda obs, mask: int(np.flatnonzero(mask)[-1]))
    assert choose(p, g, g.current) in g.legal_actions()


# ---------------------------------------------------------------- PettingZoo
def test_pettingzoo_api():
    try:
        from pettingzoo.test import api_test
        from estimation.pz_env import env
    except ImportError:
        pytest.skip("pettingzoo not installed (run uv sync)")
    api_test(env(n_hands=1), num_cycles=500, verbose_progress=False)
    e = env(n_hands=1, reward="score")
    e.reset(seed=3)
    total = {a: 0.0 for a in e.possible_agents}
    rng = np.random.default_rng(0)
    for agent in e.agent_iter():
        obs, r, term, trunc, info = e.last()
        total[agent] += r
        if term or trunc:
            e.step(None)
            continue
        assert obs["observation"].shape == (OBS_SIZE,)
        e.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    assert np.allclose([total[a] for a in e.possible_agents], e.unwrapped.game.totals)


# ---------------------------------------------------------------- pinned encoding (for the JS port)
def test_observation_matches_golden_fixture():
    """If this fails you changed the observation layout: bump OBS_VERSION,
    regenerate with `uv run python tests/make_golden.py`, and update docs/ENV.md and
    the JavaScript encoder."""
    data = json.loads(GOLDEN.read_text())
    assert data["obs_version"] == OBS_VERSION and data["obs_size"] == OBS_SIZE
    for case in data["cases"]:
        g = Game(seed=case["seed"], n_hands=case["n_hands"], dealer=case["dealer"], start_hand=case["start_hand"])
        for step in case["steps"]:
            seat = step["seat"]
            assert g.current == seat
            v = encode(g, seat)
            nz = np.flatnonzero(v)
            assert nz.tolist() == step["idx"]
            assert np.allclose(v[nz], step["val"], atol=1e-6)
            assert np.flatnonzero(legal_mask(g)).tolist() == step["legal"]
            g.step(step["action"])
        assert g.totals == case["totals"]
