"""Tests for the Deep Monte Carlo trainer. Skipped without PyTorch (the `train` dependency group)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from estimation import actions as A  # noqa: E402
from estimation import dmc  # noqa: E402
from estimation.engine import Game  # noqa: E402
from estimation.observation import OBS_SIZE, encode  # noqa: E402


def small_agent(**kw):
    torch.manual_seed(0)
    return dmc.DMCAgent(hidden=32, layers=2, **kw)


def test_each_network_gets_only_its_own_moves_and_always_plays_legally():
    trainer = dmc.Trainer(small_agent(), num_envs=16, eps_bid=0.5, eps_play=0.5)   # the env refuses illegal moves
    data = trainer.collect(40)
    assert data["bid"][1].max() < A.PLAY_OFFSET <= data["play"][1].min()


def test_every_move_of_a_hand_is_trained_towards_that_hands_result():
    trainer = dmc.Trainer(small_agent(), num_envs=1, eps_bid=1, eps_play=1, reward_scale=1)
    seen = []
    step = trainer.env.step

    def spy(actions):
        out = step(actions)
        seen.extend(i["returns"] for i in out[6] if i)
        return out
    trainer.env.step = spy
    while not seen or not seen[-1].any():                      # skip hands where nobody scored
        seen.clear()
        data = trainer.collect(1)
    results = np.concatenate([data["bid"][2], data["play"][2]])
    assert set(np.round(results, 3)) == set(np.round(seen[0], 3))
    assert abs(seen[0].sum()) < 1e-3


def test_bidding_network_does_not_see_the_play_or_the_game_score():
    assert not {"trick_of", "leaders", "played_by", "totals", "multiplier"} & set(dmc.BID_SECTIONS)
    assert {"bids_made", "passed_at", "hand", "estimate"} <= set(dmc.BID_SECTIONS)
    assert dmc.PLAY_ORDER <= set(dmc.PLAY_SECTIONS)
    assert not dmc.PLAY_ORDER & set(small_agent(play_order=False).nets["play"].config["sections"])


def test_card_facts_say_which_cards_take_the_trick():
    from estimation.engine import trick_winner
    net, rng, checked = small_agent().nets["play"], np.random.default_rng(3), 0
    for seed in range(12):
        g = Game(seed=seed, n_hands=1, start_hand=seed % 18)
        while not g.done:
            h, seat = g.hand, g.current
            if h.phase == "playing":
                facts = net.facts(torch.from_numpy(encode(g, seat)[None]))[0].numpy()
                unseen = [c for s in range(4) if s != seat for c in h.hands[s]]
                for a in g.legal_actions():
                    c = a - A.PLAY_OFFSET
                    assert facts[c, 0] == (trick_winner(h.trick + [(seat, c)], h.trump) == seat)
                    assert round(facts[c, 1] * 4) == sum(u // 13 == c // 13 and u > c for u in unseen)
                    assert round(facts[c, 3] * 4) == sum(u // 13 == c // 13 and u < c for u in unseen)
                    checked += 1
            g.step(int(rng.choice(g.legal_actions())))
    assert checked > 1000


def test_learning_reduces_the_error_on_the_same_hands():
    trainer = dmc.Trainer(small_agent(), num_envs=32, lr=3e-3)
    data = trainer.collect(60)
    first = trainer.learn(data)
    for _ in range(15):
        last = trainer.learn(data)
    assert last["bid"] < first["bid"] and last["play"] < first["play"]


def test_workers_play_the_hands_and_follow_the_learner():
    trainer = dmc.ParallelTrainer(small_agent(), workers=2, num_envs=16)
    try:
        for _ in range(2):
            before = trainer.hands
            data = trainer.collect(20)
            assert trainer.hands - before >= 20 and 0 <= trainer.stats["passed_out"] <= 1
            assert data["bid"][1].max() < A.PLAY_OFFSET <= data["play"][1].min()
            assert all(len(o) == len(a) == len(r) for o, a, r in data.values())
            trainer.learn(data)
    finally:
        trainer.close()
    assert all(p.exitcode == 0 for p in trainer.processes)


def test_a_saved_agent_plays_the_same(tmp_path):
    agent = small_agent(play_order=False)
    torch.save(agent.state(), tmp_path / "a.pt")
    again = dmc.DMCAgent.load(tmp_path / "a.pt")
    g = Game(seed=4)
    while not g.done and len(g.hand_log) < 2:
        obs, mask = encode(g, g.current)[None], np.zeros((1, A.N_ACTIONS), dtype=bool)
        mask[0, g.legal_actions()] = True
        assert obs.shape == (1, OBS_SIZE)
        a = agent.act(obs, mask)
        assert a == again.act(obs, mask)
        g.step(int(a[0]))
