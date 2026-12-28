import random

import numpy as np
import pytest

from estimation import actions as A
from estimation.bots import HeuristicBot, RandomBot
from estimation.cards import CLUBS, DIAMONDS, HEARTS, NO_TRUMP, SPADES, deal, make_card, parse_card
from estimation.engine import BIDDING, CALLING, DASHING, DONE, PASSED, PLAYING, Game, Hand, IllegalAction, score_hand, trick_winner
from estimation.env import EstimationEnv
from estimation.observation import OBS_SIZE, encode
from estimation.rules import DEFAULT_RULES as R


def cards(*names):
    return [parse_card(n) for n in names]


def suit_hands():
    """Seat 0 all clubs, 1 all diamonds, 2 all hearts, 3 all spades."""
    return [list(range(s * 13, s * 13 + 13)) for s in range(4)]


def fresh_hand(seed=0, dealer=3, index=0, dashes=()):
    """A new hand. Bidding hands are moved past the Dash Call round, with
    the seats in `dashes` calling Dash."""
    h = Hand(deal(random.Random(seed)), dealer=dealer, hand_index=index)
    while h.phase == DASHING:
        h.step(A.DASH if h.current in dashes else A.PASS)
    return h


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
    for _ in range(4):
        h.step(A.PASS)  # no Dash Calls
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
        h.step(HeuristicBot().act(h, h.current) if h.phase != BIDDING or h.high_bidder() is not None
               else A.bid_action(4, SPADES))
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


def test_a_bid_must_beat_the_highest_by_number_or_suit():
    h = fresh_hand(dealer=3)
    assert h.current == 0
    h.step(A.bid_action(5, SPADES))
    legal = h.legal_actions()
    assert A.bid_action(5, NO_TRUMP) in legal and A.bid_action(6, CLUBS) in legal
    assert A.bid_action(5, SPADES) not in legal and A.bid_action(5, HEARTS) not in legal


def test_outbid_players_can_raise_until_the_rest_pass():
    h = fresh_hand(dealer=3)
    h.step(A.bid_action(4, CLUBS))       # seat 0
    h.step(A.bid_action(4, HEARTS))      # seat 1
    h.step(A.PASS)                       # seat 2
    h.step(A.PASS)                       # seat 3
    assert h.phase == BIDDING and h.current == 0
    h.step(A.bid_action(5, CLUBS))
    assert h.current == 1                # seats 2 and 3 are out for good
    h.step(A.PASS)
    assert h.phase == CALLING and h.declarer == 0 and h.trump == CLUBS and h.estimates[0] == 5
    assert h.bids[1] == (4, HEARTS) and h.passed[1]


def test_dash_calls_come_before_bidding_and_at_most_two():
    h = Hand(deal(random.Random(0)), dealer=3)
    assert h.phase == DASHING and h.legal_actions() == [A.PASS, A.DASH]
    h.step(A.DASH)
    h.step(A.PASS)
    h.step(A.DASH)
    assert h.legal_actions() == [A.PASS]
    h.step(A.PASS)
    assert h.phase == BIDDING and h.current == 1    # seat 0 dashed, so it doesn't bid


def test_all_pass_ends_the_hand():
    h = fresh_hand()
    for _ in range(4):
        h.step(A.PASS)
    assert h.phase == PASSED and h.done


def test_all_pass_counts_as_a_hand_scores_nothing_and_doubles_the_next():
    g = Game(seed=1)
    for n, expected in enumerate((2, 4, 4), start=1):
        for _ in range(7):               # nobody dashes, nobody bids
            assert g.step(A.PASS) is None
        assert g.step(A.PASS) == [0, 0, 0, 0]
        assert g.multiplier == expected and g.hand_index == n and len(g.hand_log) == n
        assert g.hand_log[-1]["passed"] and g.totals == [0, 0, 0, 0]
    assert g.passed_hands == 3 and g.current == g.hand.first == 0    # still the seat after the dealer


def test_all_pass_leaves_the_last_declarer_acting_first():
    g = Game(seed=2)
    bot = HeuristicBot()
    while not g.hand_log:
        g.step(bot.act(g.hand, g.current))
    declarer = g.hand_log[0]["declarer"]
    for _ in range(8):
        g.step(A.PASS)
    assert g.hand_log[1]["passed"] and g.current == declarer


def test_a_game_can_end_on_an_all_pass():
    g = Game(seed=3, n_hands=1)
    for _ in range(8):
        g.step(A.PASS)
    assert g.done and g.totals == [0, 0, 0, 0]


def test_previous_declarer_acts_first():
    g = Game(seed=2, dealer=1)
    assert g.current == 2
    bot = HeuristicBot()
    while len(g.hand_log) < 18:
        n = len(g.hand_log)
        g.step(bot.act(g.hand, g.current))
        if n < len(g.hand_log) < 18:
            assert g.hand.first == g.current == g.hand_log[-1]["declarer"]


# ---------------------------------------------------------------- calling
def test_calls_are_capped_and_dash_players_skip_calling():
    h = fresh_hand(dealer=3, dashes=(0,))
    h.step(A.bid_action(5, SPADES))      # seat 1 declares
    h.step(A.PASS)                       # seat 2
    h.step(A.PASS)                       # seat 3
    assert h.call_order == [2, 3] and h.estimates[0] == 0 and h.estimates[1] == 5
    assert max(A.decode(a)[1] for a in h.legal_actions()) == 5


def test_at_most_two_players_on_zero_counting_dashes_and_calls():
    h = fresh_hand(dealer=3, dashes=(0,))
    h.step(A.bid_action(5, SPADES))
    h.step(A.PASS)
    h.step(A.PASS)
    assert A.call_action(0) in h.legal_actions()
    h.step(A.call_action(0))
    assert A.call_action(0) not in h.legal_actions()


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


def test_super_call_changes_trump_and_only_a_higher_one_overrides_it():
    h = fresh_hand(index=13, dealer=3)   # No Trump
    legal = h.legal_actions()
    assert A.DASH not in legal and A.call_action(0) in legal
    assert A.bid_action(7, SPADES) not in legal and A.bid_action(8, NO_TRUMP) not in legal
    h.step(A.bid_action(8, SPADES))
    assert h.trump == SPADES and h.estimates[0] == 8 and h.phase == CALLING
    legal = h.legal_actions()
    assert A.bid_action(8, HEARTS) not in legal and A.bid_action(9, HEARTS) in legal and A.call_action(8) in legal
    h.step(A.call_action(3))
    h.step(A.bid_action(9, HEARTS))
    assert h.trump == HEARTS and h.estimates[1] == 3
    h.step(A.call_action(1))
    assert h.declarer == 2 and h.phase == PLAYING


def test_super_call_has_to_beat_plain_calls_too():
    h = fresh_hand(index=13, dealer=3)   # No Trump
    h.step(A.call_action(10))
    legal = h.legal_actions()
    assert A.bid_action(8, SPADES) not in legal and A.bid_action(10, SPADES) not in legal
    assert A.bid_action(11, SPADES) in legal and A.call_action(8) in legal
    h.step(A.call_action(8))
    assert h.trump == NO_TRUMP
    h.step(A.bid_action(11, SPADES))
    h.step(A.call_action(1))
    assert h.trump == SPADES and h.declarer == 2


# ---------------------------------------------------------------- scoring
def score(estimates, tricks, declarer=0, dashed=(False,) * 4, last=3):
    return score_hand(list(estimates), list(tricks), declarer, list(dashed), last, R)[0]


def test_declarer_with_and_plain_calls():
    # declarer 5 (made), seat1 With 5 (made), seat2 plain 2 (missed), last caller 3 (missed) total 15 -> risk
    s = score([5, 5, 2, 3], [5, 5, 1, 2])
    assert s[0] == 5 + 20
    assert s[1] == 5 + 20
    assert s[2] == -10 - 1
    assert s[3] == -10 - 1 - 10


def test_a_miss_costs_ten_plus_the_tricks_off_by():
    # seat 2 calls 3 and wins 2, then wins 6: over and under count the same way
    assert score([5, 4, 3, 2], [5, 4, 2, 2])[2] == -10 - 1 - 10    # the only one to miss
    assert score([5, 4, 3, 2], [5, 1, 6, 1])[2] == -10 - 3
    assert score([5, 4, 3, 2], [5, 6, 1, 1])[2] == -10 - 2


def test_missed_with_loses_ten_more():
    # seat 1 calls the declarer's 5 and wins 4; seat 2 misses too, so no only-loser penalty
    assert score([5, 5, 2, 2], [5, 4, 3, 1])[1] == -10 - 1 - 10


def test_risk_levels_for_last_caller():
    # total 14 (1 over): no risk, plain call missed
    assert score([5, 4, 3, 2], [5, 4, 1, 3])[3] == -10 - 1
    # 2 and 3 away: Risk
    assert score([4, 3, 2, 2], [4, 3, 4, 2])[3] == 2 + 10 + 10
    assert score([4, 3, 2, 1], [4, 3, 5, 1])[3] == 1 + 10 + 10
    # 4 and 5 away: Double Risk
    assert score([4, 2, 2, 1], [4, 2, 6, 1])[3] == 1 + 10 + 20
    assert score([4, 2, 1, 1], [4, 2, 6, 1])[3] == 1 + 10 + 20
    # total 17, calling the declarer's 5: Double Risk and With, missed by 4, and the only one to miss
    assert score([5, 4, 3, 5], [5, 4, 3, 1])[3] == -10 - 4 - 10 - 20 - 10
    # 6 and 7 away: Triple Risk, then one more level for every further 2 tricks
    assert score([4, 1, 1, 1], [4, 1, 7, 1])[3] == 1 + 10 + 30
    assert score([8, 4, 4, 4], [8, 1, 4, 0])[3] == -10 - 4 - 30      # total 20
    assert score([8, 5, 4, 5], [8, 1, 4, 0])[3] == -10 - 5 - 40      # total 22, 9 away
    assert score([4, 1, 0, 0], [4, 5, 4, 0])[3] == 0 + 10 + 40       # total 5, 8 away
    assert score([8, 5, 5, 5], [8, 0, 5, 0])[3] == -10 - 5 - 50      # total 23, 10 away


def test_last_caller_who_is_also_declarer_in_a_speed_hand_gets_both():
    assert score([3, 3, 4, 5], [3, 3, 2, 5], declarer=3)[3] == 5 + 10 + 10 + 10


def test_dash_scores_and_under_bonus():
    dashed = (False, True, False, False)
    over = score([6, 0, 4, 4], [6, 0, 4, 3], dashed=dashed)       # total 14, over
    under = score([6, 0, 3, 2], [6, 0, 3, 4], dashed=dashed)      # total 11, under
    assert over[1] == 25
    assert under[1] == 33
    missed = score([6, 0, 3, 2], [6, 1, 3, 3], dashed=dashed)
    assert missed[1] == -33          # flat, however many tricks it took
    missed_over = score([6, 0, 4, 4], [6, 1, 4, 2], dashed=dashed)
    assert missed_over[1] == -25


def test_only_winner_and_only_loser():
    s = score([5, 3, 2, 2], [5, 4, 3, 1])           # only seat 0 made it
    assert s[0] == 5 + 20 + 10
    s = score([5, 3, 2, 2], [5, 3, 2, 3])           # three made, seat 3 missed (total 12, plain)
    assert s[3] == -10 - 1 - 10


def test_call_of_eight_is_not_doubled():
    s = score([8, 2, 1, 1], [8, 2, 1, 2])           # total 12, seat 3 plain miss
    assert s == [8 + 20, 2 + 10, 1 + 10, -10 - 1 - 10]   # seat 3 is also the only loser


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
        raised = prev["saydeh"] or prev["passed"]
        assert cur["multiplier"] == (min(prev["multiplier"] * 2, 4) if raised else 1)
        assert cur["multiplier"] <= 4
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
                assert h.total_called() != 13 and h.zeros() <= 2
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
