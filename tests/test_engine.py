import random

import numpy as np
import pytest

from estimation import actions as A
from estimation.bots import HeuristicBot, RandomBot
from estimation.cards import CLUBS, DIAMONDS, HEARTS, NO_TRUMP, SPADES, deal, make_card, parse_card
from estimation.engine import BIDDING, CALLING, DONE, PLAYING, REDEAL, Game, Hand, IllegalAction, score_hand, trick_winner
from estimation.env import EstimationEnv
from estimation.observation import OBS_SIZE, encode
from estimation.rules import DEFAULT_RULES as R


def cards(*names):
    return [parse_card(n) for n in names]


def suit_hands():
    """Seat 0 all clubs, 1 all diamonds, 2 all hearts, 3 all spades."""
    return [list(range(s * 13, s * 13 + 13)) for s in range(4)]


def fresh_hand(seed=0, dealer=3, index=0):
    return Hand(deal(random.Random(seed)), dealer=dealer, hand_index=index)


# ---------------------------------------------------------------- cards and tricks
def test_deal_is_a_full_deck():
    hands = deal(random.Random(1))
    assert sorted(c for h in hands for c in h) == list(range(52))
    assert all(len(h) == 13 for h in hands)


def test_low_trump_beats_high_cards_of_led_suit():
    trick = list(zip(range(4), cards("AH", "KH", "2C", "QH")))
    assert trick_winner(trick, CLUBS) == 2


def test_higher_trump_wins():
    trick = list(zip(range(4), cards("AH", "3C", "2C", "QH")))
    assert trick_winner(trick, CLUBS) == 1


def test_off_suit_card_never_wins_without_trump():
    trick = list(zip(range(4), cards("2H", "AS", "5H", "KD")))
    assert trick_winner(trick, CLUBS) == 2
    assert trick_winner(trick, NO_TRUMP) == 2


def test_must_follow_suit():
    h = Hand(suit_hands(), dealer=3)
    h.step(A.bid_action(13, CLUBS))  # seat 0
    for _ in range(3):
        h.step(A.PASS)
    for _ in range(3):
        h.step(h.legal_actions()[0])
    assert h.phase == PLAYING and h.current == 0
    h.step(A.play_action(make_card("A", "C")))
    # seat 1 holds no clubs, so every card is legal
    assert len(h.legal_actions()) == 13
    h.step(A.play_action(make_card("2", "D")))
    assert h.voids[1][CLUBS]


def test_following_restricts_to_led_suit():
    h = fresh_hand()
    while h.phase != PLAYING:
        h.step(HeuristicBot().act(h, h.current) if h.phase != BIDDING else h.legal_actions()[-1])
    lead = A.decode(h.legal_actions()[0])[1]
    h.step(A.play_action(lead))
    nxt = h.hands[h.current]
    same = [c for c in nxt if c // 13 == lead // 13]
    expected = same or nxt
    assert sorted(A.decode(a)[1] for a in h.legal_actions()) == sorted(expected)


# ---------------------------------------------------------------- bidding
def test_minimum_bid_is_four_and_illegal_actions_are_refused():
    h = fresh_hand()
    legal = h.legal_actions()
    assert A.bid_action(4, CLUBS) in legal
    assert A.call_action(3) not in legal
    with pytest.raises(IllegalAction):
        h.step(A.call_action(3))


def test_bidding_starts_after_dealer_and_highest_wins_with_suit_tiebreak():
    h = fresh_hand(dealer=3)
    assert h.current == 0
    h.step(A.bid_action(5, SPADES))
    h.step(A.bid_action(5, NO_TRUMP))
    h.step(A.bid_action(5, HEARTS))
    h.step(A.PASS)
    assert h.declarer == 1 and h.trump == NO_TRUMP and h.phase == CALLING


def test_exact_tie_goes_to_first_bidder():
    h = fresh_hand(dealer=3)
    h.step(A.bid_action(6, HEARTS))
    h.step(A.bid_action(6, HEARTS))
    h.step(A.PASS)
    h.step(A.PASS)
    assert h.declarer == 0


def test_at_most_two_dashes():
    h = fresh_hand(dealer=3)
    h.step(A.DASH)
    h.step(A.DASH)
    assert A.DASH not in h.legal_actions()


def test_all_pass_means_redeal():
    h = fresh_hand()
    for _ in range(4):
        h.step(A.PASS)
    assert h.phase == REDEAL and h.done


# ---------------------------------------------------------------- calling
def test_calls_are_capped_and_dash_players_skip_calling():
    h = fresh_hand(dealer=3)
    h.step(A.DASH)                       # seat 0
    h.step(A.bid_action(5, SPADES))      # seat 1 declares
    h.step(A.PASS)                       # seat 2
    h.step(A.PASS)                       # seat 3
    assert h.call_order == [2, 3] and h.estimates[0] == 0 and h.estimates[1] == 5
    assert max(A.decode(a)[1] for a in h.legal_actions()) == 5


def test_last_caller_cannot_make_thirteen():
    h = fresh_hand(dealer=3)
    h.step(A.bid_action(6, SPADES))
    for _ in range(3):
        h.step(A.PASS)
    h.step(A.call_action(3))
    h.step(A.call_action(2))
    assert h.current == h.last_caller == 3
    assert A.call_action(2) not in h.legal_actions()   # 6 + 3 + 2 + 2 = 13
    assert A.call_action(1) in h.legal_actions()


def test_speed_hands_have_fixed_trump_and_no_bidding():
    for i, trump in enumerate([NO_TRUMP, SPADES, HEARTS, DIAMONDS, CLUBS]):
        h = fresh_hand(index=13 + i)
        assert h.phase == CALLING and h.trump == trump and h.call_order == [0, 1, 2, 3]


def test_speed_hand_declarer_is_first_highest_caller():
    h = fresh_hand(index=13, dealer=3)
    for k in (3, 5, 5, 1):
        h.step(A.call_action(k))
    assert h.declarer == 1 and h.current == 1 and h.phase == PLAYING


# ---------------------------------------------------------------- scoring
def score(estimates, tricks, declarer=0, dashed=(False,) * 4, last=3):
    return score_hand(list(estimates), list(tricks), declarer, list(dashed), last, R)[0]


def test_declarer_with_and_plain_calls():
    # declarer 5 (made), seat1 With 5 (made), seat2 plain 2 (missed), last caller 3 (missed) total 15 -> risk
    s = score([5, 5, 2, 3], [5, 5, 1, 2])
    assert s[0] == 5 + 20
    assert s[1] == 5 + 20
    assert s[2] == -1 + 0
    assert s[3] == -1 - 10


def test_missed_with_loses_ten():
    # seat 1 calls the declarer's 5 and wins 4; seat 2 misses too, so no only-loser penalty
    assert score([5, 5, 2, 2], [5, 4, 3, 1])[1] == -1 - 10


def test_risk_levels_for_last_caller():
    # total 11 (2 under): risk made
    assert score([4, 3, 2, 2], [4, 3, 4, 2])[3] == 2 + 20
    # total 9 (4 under): double risk made
    assert score([4, 2, 2, 1], [4, 2, 6, 1])[3] == 1 + 30
    # total 17, calling the declarer's 5: double risk with, missed by 4, and the only one to miss
    assert score([5, 4, 3, 5], [5, 4, 3, 1])[3] == -4 - 30 - 10
    # total 14 (1 over): no risk, plain call made
    assert score([5, 4, 3, 2], [5, 4, 1, 3])[3] == -1 + 0


def test_dash_scores_and_under_bonus():
    dashed = (False, True, False, False)
    over = score([6, 0, 4, 4], [6, 0, 4, 3], dashed=dashed)       # total 14, over
    under = score([6, 0, 3, 2], [6, 0, 3, 4], dashed=dashed)      # total 11, under
    assert over[1] == 25
    assert under[1] == 33
    missed = score([6, 0, 3, 2], [6, 1, 3, 3], dashed=dashed)
    assert missed[1] == -1 - 33
    missed_over = score([6, 0, 4, 4], [6, 1, 4, 2], dashed=dashed)
    assert missed_over[1] == -1 - 25


def test_only_winner_and_only_loser():
    s = score([5, 3, 2, 2], [5, 4, 3, 1])           # only seat 0 made it
    assert s[0] == 5 + 20 + 10
    s = score([5, 3, 2, 2], [5, 3, 2, 3])           # three made, seat 3 missed (total 12, plain)
    assert s[3] == -1 + 0 - 10


def test_call_of_eight_doubles_every_score_once():
    s = score([8, 2, 1, 1], [8, 2, 1, 2])           # total 12, seat 3 plain miss
    assert s[0] == (8 + 20) * 2
    assert s[1] == (2 + 10) * 2
    assert s[3] == (-1 + 0 - 10) * 2               # only loser too


def test_saydeh_scores_nothing_and_doubles_the_next_hand():
    est, info = score_hand([5, 3, 2, 2], [4, 4, 4, 1], 0, [False] * 4, 3, R)
    assert info["saydeh"] and est == [0, 0, 0, 0]


def test_game_applies_saydeh_multiplier_and_counts_hands():
    g = Game(seed=3, n_hands=6)
    bot = RandomBot(0)
    while not g.done:
        g.step(bot.act(g.hand, g.current))
    assert len(g.hand_log) == 6
    for prev, cur in zip(g.hand_log, g.hand_log[1:]):
        expected = prev["multiplier"] * 2 if prev["saydeh"] else 1
        assert cur["multiplier"] == expected
    assert g.totals == [sum(h["scores"][s] for h in g.hand_log) for s in range(4)]


# ---------------------------------------------------------------- whole games
@pytest.mark.parametrize("bot_cls", [RandomBot, HeuristicBot])
def test_many_full_games_keep_invariants(bot_cls):
    for seed in range(40):
        g = Game(seed=seed)
        bot = bot_cls() if bot_cls is HeuristicBot else bot_cls(seed)
        while not g.done:
            h = g.hand
            legal = h.legal_actions()
            assert legal, "a live hand always has a legal action"
            g.step(bot.act(h, g.current))
            if h.phase == DONE:
                assert sum(h.tricks_won) == 13
                assert all(not cs for cs in h.hands)
                assert h.total_called() != 13
                assert all(e <= h.call_cap() for s, e in enumerate(h.estimates) if s != h.declarer)
        assert len(g.hand_log) == 18


def test_heuristic_beats_random():
    wins = 0
    for seed in range(60):
        g = Game(seed=seed, n_hands=18)
        players = {0: HeuristicBot(), 1: RandomBot(seed), 2: RandomBot(seed + 1), 3: RandomBot(seed + 2)}
        while not g.done:
            g.step(players[g.current].act(g.hand, g.current))
        wins += g.winner() == 0
    assert wins > 30, wins


# ---------------------------------------------------------------- env and observations
def test_env_runs_and_is_deterministic():
    def run(seed):
        env = EstimationEnv(n_hands=2)
        obs, info = env.reset(seed=seed)
        rng = np.random.default_rng(0)
        total = np.zeros(4)
        while True:
            assert obs.shape == (OBS_SIZE,) and info["legal_mask"].any()
            a = rng.choice(np.flatnonzero(info["legal_mask"]))
            obs, r, done, info = env.step(a)
            total += r
            if done:
                return total, info["totals"]
    a, b = run(5), run(5)
    assert np.allclose(a[0], b[0]) and a[1] == b[1]
    assert np.allclose(a[0], a[1])


def test_observation_hides_other_hands():
    h = fresh_hand()
    v0, v1 = encode(h, 0), encode(h, 1)
    assert v0[:52].sum() == 13 and v1[:52].sum() == 13
    assert not np.array_equal(v0[:52], v1[:52])
