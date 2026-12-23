"""Baseline players. Every RL model gets measured against these two.

RandomBot plays any legal action. HeuristicBot counts likely tricks from
high cards and trump length, calls that, and then tries to win exactly that
many tricks. Both read only what their own seat can see.
"""

import random

from . import actions as A
from .cards import NO_TRUMP, rank_of, suit_of
from .engine import BIDDING, CALLING, trick_winner


class RandomBot:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, hand, seat):
        return self.rng.choice(hand.legal_actions())


def expected_tricks(cards, trump):
    """Rough count of tricks a 13-card hand should take with `trump`."""
    by_suit = {s: sorted((rank_of(c) for c in cards if suit_of(c) == s), reverse=True) for s in range(4)}
    total = 0.0
    for s, ranks in by_suit.items():
        n = len(ranks)
        if trump != NO_TRUMP and s == trump:
            total += sum(1.0 for r in ranks if r >= 10)           # Q, K, A of trump
            total += max(0, n - 3) * 0.8                          # long trumps
            continue
        if 12 in ranks:
            total += 1.0
        if 11 in ranks and n >= 2:
            total += 0.7
        if 10 in ranks and n >= 3:
            total += 0.4
        if trump == NO_TRUMP and n >= 5:
            total += (n - 4) * 0.5
        if trump != NO_TRUMP and n <= 1 and len(by_suit[trump]) >= 3:
            total += 0.5 if n == 0 else 0.3                       # ruffing chances
    return total


class HeuristicBot:
    def act(self, hand, seat):
        legal = hand.legal_actions()
        cards = hand.hands[seat]
        if hand.phase == BIDDING:
            return self._bid(cards, legal)
        if hand.phase == CALLING:
            return self._call(cards, hand.trump, legal)
        return self._play(hand, seat, legal)

    def _bid(self, cards, legal):
        best_suit = max(range(5), key=lambda s: expected_tricks(cards, s))
        est = expected_tricks(cards, best_suit)
        n = int(round(est))
        if n >= A.MIN_BID:
            return A.bid_action(min(n, A.MAX_BID), best_suit)
        if est < 0.8 and A.DASH in legal:
            return A.DASH
        return A.PASS

    def _call(self, cards, trump, legal):
        want = int(round(expected_tricks(cards, trump)))
        ks = [A.decode(a)[1] for a in legal]
        return A.call_action(min(ks, key=lambda k: (abs(k - want), k)))

    def _play(self, hand, seat, legal):
        options = [A.decode(a)[1] for a in legal]
        need = hand.estimates[seat] - hand.tricks_won[seat]
        trump = hand.trump

        def strength(c):
            # trumps above everything else, then by rank
            return (trump != NO_TRUMP and suit_of(c) == trump, rank_of(c))

        if not hand.trick:  # leading
            return A.play_action(max(options, key=strength) if need > 0 else min(options, key=strength))

        def wins_now(c):
            return trick_winner(hand.trick + [(seat, c)], trump) == seat

        winners = [c for c in options if wins_now(c)]
        losers = [c for c in options if not wins_now(c)]
        if need > 0 and winners:
            return A.play_action(min(winners, key=strength))      # cheapest card that wins
        if need <= 0 and losers:
            return A.play_action(max(losers, key=strength))       # dump the highest safe card
        return A.play_action(min(options, key=strength))
