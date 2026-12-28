"""The rules engine: one hand (`Hand`) and a full game of 18 hands (`Game`).

Seats are 0..3 and play moves to ``(seat + 1) % 4``, which stands for the
counter-clockwise order of the real game. The engine is pure Python with no
dependencies, deterministic given an RNG, and never trusts its caller:
every action is checked against `legal_actions()`.
"""

import random

from . import actions as A
from .cards import NO_TRUMP, deal, rank_of, suit_of
from .rules import DEFAULT_RULES, Rules

DASHING, BIDDING, CALLING, PLAYING, DONE, PASSED = "dashing", "bidding", "calling", "playing", "done", "passed"

# In this order a later bid always beats an earlier one: number first, then suit.
_NUMBER_BIDS = [A.bid_action(n, s) for n in range(A.MIN_BID, A.MAX_BID + 1) for s in range(5)]


class IllegalAction(ValueError):
    pass


class Hand:
    """One deal: Dash Calls, an auction and calling (or just calling in a speed
    hand), then 13 tricks. `first` is the seat that acts first; it defaults to
    the seat after the dealer."""

    def __init__(self, hands, dealer=0, hand_index=0, rules: Rules = DEFAULT_RULES, first=None):
        assert len(hands) == 4 and all(len(h) == 13 for h in hands)
        assert len({c for h in hands for c in h}) == 52, "hands must hold 52 distinct cards"
        self.rules = rules
        self.dealer = dealer
        self.hand_index = hand_index
        self.speed = hand_index >= rules.n_bidding_hands
        self.hands = [sorted(h) for h in hands]
        self.initial_hands = [list(h) for h in self.hands]

        self.bids = [None] * 4          # each seat's latest (n, suit): auction bids, or Super Calls in speed hands
        self.passed = [False] * 4       # out of the auction
        self.dashed = [False] * 4       # made a Dash Call
        self.estimates = [None] * 4
        self.declarer = None
        self.trump = None
        self.call_order = []
        self.last_caller = None
        self.tricks_won = [0] * 4
        self.trick = []                 # [(seat, card), ...] for the trick in progress
        self.leader = None
        self.played = [[] for _ in range(4)]   # cards each seat has played
        self.tricks = []                # completed tricks: (leader, [(seat, card)], winner)
        self.voids = [[False] * 4 for _ in range(4)]  # voids[seat][suit], public knowledge
        self.history = []               # (seat, action)
        self._legal = None              # cached legal_actions() for the current state

        self.first = (dealer + 1) % 4 if first is None else first
        order = [(self.first + i) % 4 for i in range(4)]
        self.current = self.first
        if self.speed:
            self.trump = rules.speed_trumps[hand_index - rules.n_bidding_hands]
            self.phase = CALLING
            self.call_order = order
            self.last_caller = order[-1]
            self._call_pos = 0
        else:
            self.phase = DASHING
            self._dash_order = order
            self._dash_pos = 0

    # ------------------------------------------------------------------ queries
    @property
    def done(self):
        return self.phase in (DONE, PASSED)

    def call_cap(self):
        if self.speed:
            return 13
        return self.bids[self.declarer][0]

    def high_bidder(self):
        """Seat holding the highest bid so far, or None."""
        seats = [s for s in range(4) if self.bids[s] is not None]
        return max(seats, key=lambda s: self.bids[s]) if seats else None

    def zeros(self):
        """Players already committed to zero: Dash Calls and calls of 0."""
        return sum(1 for s in range(4) if self.dashed[s] or self.estimates[s] == 0)

    def total_called(self):
        return sum(e for e in self.estimates if e is not None)

    def led_suit(self):
        return suit_of(self.trick[0][1]) if self.trick else None

    def legal_actions(self):
        """Legal action ids for the seat to act. The list is cached until the
        next step, so treat it as read-only."""
        if self._legal is None:
            self._legal = self._compute_legal()
        return self._legal

    def _compute_legal(self):
        if self.phase == DASHING:
            return [A.PASS, A.DASH] if sum(self.dashed) < self.rules.max_zeros else [A.PASS]
        if self.phase == BIDDING:
            best = self.high_bidder()
            if best is None:
                return [A.PASS] + _NUMBER_BIDS
            return [A.PASS] + _NUMBER_BIDS[_NUMBER_BIDS.index(A.bid_action(*self.bids[best])) + 1:]
        if self.phase == CALLING:
            ks = list(range(self.call_cap() + 1))
            if self.zeros() >= self.rules.max_zeros:
                ks.remove(0)
            if self.current == self.last_caller:
                ks = [k for k in ks if self.total_called() + k != 13]
            legal = [A.call_action(k) for k in ks]
            if self.speed:
                # Super Call: a big call that also changes the trump. It has to
                # beat any earlier Super Call by number.
                best = self.high_bidder()
                low = self.rules.super_call if best is None else max(self.rules.super_call, self.bids[best][0] + 1)
                legal += [A.bid_action(k, s) for k in ks if k >= low for s in range(5) if s != self.trump]
            return legal
        if self.phase == PLAYING:
            hand = self.hands[self.current]
            led = self.led_suit()
            if led is not None:
                follow = [c for c in hand if suit_of(c) == led]
                if follow:
                    return [A.play_action(c) for c in follow]
            return [A.play_action(c) for c in hand]
        return []

    def legal_mask(self):
        mask = [False] * A.N_ACTIONS
        for a in self.legal_actions():
            mask[a] = True
        return mask

    # ------------------------------------------------------------------ actions
    def step(self, action: int):
        if action not in self.legal_actions():
            raise IllegalAction(f"{A.action_str(action)} is not legal for seat {self.current} in {self.phase}")
        seat = self.current
        self._legal = None
        self.history.append((seat, action))
        kind, payload = A.decode(action)
        if self.phase == DASHING:
            self._dash(seat, kind)
        elif self.phase == BIDDING:
            self._bid(seat, kind, payload)
        elif self.phase == CALLING:
            if kind == "bid":            # Super Call
                self.bids[seat] = payload
                k, self.trump = payload
            else:
                k = payload
            self._call(seat, k)
        else:
            self._play(seat, payload)

    def _dash(self, seat, kind):
        if kind == "dash":
            self.dashed[seat] = True
            self.estimates[seat] = 0
        self._dash_pos += 1
        if self._dash_pos < 4:
            self.current = self._dash_order[self._dash_pos]
            return
        self.phase = BIDDING
        self.current = next(s for s in self._dash_order if not self.dashed[s])

    def _bid(self, seat, kind, payload):
        """An ascending auction: raise or pass, and a pass is final."""
        if kind == "pass":
            self.passed[seat] = True
        else:
            self.bids[seat] = payload
        active = [s for s in range(4) if not self.passed[s] and not self.dashed[s]]
        if not active:
            self.phase = PASSED  # nobody made a number bid
            self.current = None
            return
        best = self.high_bidder()
        if active != [best]:
            self.current = next(s for s in ((seat + i) % 4 for i in range(1, 5)) if s in active)
            return
        self.declarer = best
        self.estimates[best], self.trump = self.bids[best]
        self.call_order = [(best + i) % 4 for i in range(1, 4) if not self.dashed[(best + i) % 4]]
        self.last_caller = self.call_order[-1]
        self._call_pos = 0
        self.phase = CALLING
        self.current = self.call_order[0]

    def _call(self, seat, k):
        self.estimates[seat] = k
        self._call_pos += 1
        if self._call_pos < len(self.call_order):
            self.current = self.call_order[self._call_pos]
            return
        if self.speed:
            # The first player to make the highest call counts as declarer.
            top = max(self.estimates)
            self.declarer = next(s for s in self.call_order if self.estimates[s] == top)
        self.phase = PLAYING
        self.leader = self.declarer
        self.current = self.declarer

    def _play(self, seat, card):
        led = self.led_suit()
        if led is not None and suit_of(card) != led:
            self.voids[seat][led] = True
        self.hands[seat].remove(card)
        self.played[seat].append(card)
        self.trick.append((seat, card))
        if len(self.trick) < 4:
            self.current = (seat + 1) % 4
            return
        winner = trick_winner(self.trick, self.trump)
        self.tricks.append((self.leader, list(self.trick), winner))
        self.tricks_won[winner] += 1
        self.trick = []
        self.leader = winner
        self.current = winner
        if len(self.tricks) == 13:
            self.phase = DONE
            self.current = None

    # ------------------------------------------------------------------ scoring
    def scores(self):
        """Score of each seat for this hand, before any Sa'aydeh multiplier.

        Returns (scores, info). info["saydeh"] is True when nobody made their
        call, in which case every score is 0.
        """
        assert self.phase == DONE
        return score_hand(self.estimates, self.tricks_won, self.declarer, self.dashed,
                          self.last_caller, self.rules)


def trick_winner(trick, trump):
    """Seat that wins a completed trick of [(seat, card)] under `trump` (4 = No Trump)."""
    led = suit_of(trick[0][1])
    trumps = [(s, c) for s, c in trick if trump != NO_TRUMP and suit_of(c) == trump]
    pool = trumps or [(s, c) for s, c in trick if suit_of(c) == led]
    return max(pool, key=lambda sc: rank_of(sc[1]))[0]


def risk_level(total, rules: Rules = DEFAULT_RULES):
    """0 for none, 1 Risk, 2 Double Risk, 3 Triple Risk."""
    return min(rules.max_risk, abs(total - 13) // rules.risk_distance)


def score_hand(estimates, tricks_won, declarer, dashed, last_caller, rules: Rules = DEFAULT_RULES):
    total = sum(estimates)
    made = [estimates[s] == tricks_won[s] for s in range(4)]
    info = {"made": made, "total_called": total, "over": total > 13, "saydeh": not any(made)}
    if info["saydeh"]:
        return [0, 0, 0, 0], info

    scores = []
    for s in range(4):
        sign = 1 if made[s] else -1
        if dashed[s]:
            scores.append(sign * (rules.dash_over if total > 13 else rules.dash_under))
            continue
        x = estimates[s] + rules.made if made[s] else -rules.missed - abs(estimates[s] - tricks_won[s])
        if estimates[s] == estimates[declarer]:       # the declarer, or With
            x += sign * rules.caller
        if s == last_caller:
            x += sign * rules.risk * risk_level(total, rules)
        scores.append(x)

    if sum(made) == 1:
        scores[made.index(True)] += rules.only_winner
    elif sum(made) == 3:
        scores[made.index(False)] += rules.only_loser
    return scores, info


class Game:
    """A full game: 18 hands, rotating dealer, Sa'aydeh multipliers.

    The previous hand's declarer acts first; in the first hand it is the seat
    after the dealer. A hand where everybody passes scores 0 for all, counts
    toward the 18, and raises the multiplier like a Sa'aydeh.
    """

    def __init__(self, seed=None, rules: Rules = DEFAULT_RULES, n_hands=None, dealer=0, start_hand=0):
        """`start_hand` lets training start partway through a game (for
        example at a speed hand); the game then plays `n_hands` hands from
        there. The default plays hands 0..n_hands-1 as before."""
        self.rules = rules
        self.rng = random.Random(seed)
        self.n_hands = n_hands or rules.n_hands
        assert 0 <= start_hand and start_hand + self.n_hands <= rules.n_hands, "hands must fit in one game"
        self.start_hand = start_hand
        self.dealer = dealer
        self.hand_index = start_hand
        self.totals = [0, 0, 0, 0]
        self.multiplier = 1
        self.first = None    # previous declarer, who acts first in the next hand
        self.hand_log = []   # per hand: dict with estimates, tricks, scores, multiplier
        self.passed_hands = 0
        self.hand = self._new_hand()

    def _new_hand(self):
        return Hand(deal(self.rng), dealer=self.dealer, hand_index=self.hand_index,
                    rules=self.rules, first=self.first)

    def _raised_multiplier(self):
        return min(self.multiplier * self.rules.saydeh_multiplier, self.rules.max_multiplier)

    @property
    def done(self):
        return self.hand_index >= self.start_hand + self.n_hands

    @property
    def current(self):
        return None if self.done else self.hand.current

    def legal_actions(self):
        return [] if self.done else self.hand.legal_actions()

    def step(self, action):
        """Apply an action. Returns the per-seat scores if this action ended a hand, else None."""
        if self.done:
            raise IllegalAction("game is over")
        self.hand.step(action)
        if not self.hand.done:
            return None
        if self.hand.phase == PASSED:
            # nobody scores, and like a Sa'aydeh it doubles the next hand
            self.passed_hands += 1
            raw = [0, 0, 0, 0]
            info = {"made": [False] * 4, "total_called": 0, "over": False, "saydeh": False}
        else:
            raw, info = self.hand.scores()
        applied = [x * self.multiplier for x in raw]
        self.hand_log.append({"hand": self.hand_index, "estimates": list(self.hand.estimates),
                              "tricks": list(self.hand.tricks_won), "declarer": self.hand.declarer,
                              "trump": self.hand.trump, "multiplier": self.multiplier,
                              "scores": applied, "passed": self.hand.phase == PASSED, **info})
        self.totals = [t + x for t, x in zip(self.totals, applied)]
        self.multiplier = self._raised_multiplier() if info["saydeh"] or self.hand.phase == PASSED else 1
        if self.hand.declarer is not None:
            self.first = self.hand.declarer
        self.hand_index += 1
        self.dealer = (self.dealer + 1) % 4
        if not self.done:
            self.hand = self._new_hand()
        return applied

    def winner(self):
        assert self.done
        return max(range(4), key=lambda s: self.totals[s])
