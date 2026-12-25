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

BIDDING, CALLING, PLAYING, DONE, REDEAL = "bidding", "calling", "playing", "done", "redeal"

_NUMBER_BIDS = [A.bid_action(n, s) for n in range(A.MIN_BID, A.MAX_BID + 1) for s in range(5)]
_BIDS_WITH_DASH = [A.PASS, A.DASH] + _NUMBER_BIDS
_BIDS_NO_DASH = [A.PASS] + _NUMBER_BIDS


class IllegalAction(ValueError):
    pass


class Hand:
    """One deal: bidding (or speed calling), calling, then 13 tricks."""

    def __init__(self, hands, dealer=0, hand_index=0, rules: Rules = DEFAULT_RULES):
        assert len(hands) == 4 and all(len(h) == 13 for h in hands)
        assert len({c for h in hands for c in h}) == 52, "hands must hold 52 distinct cards"
        self.rules = rules
        self.dealer = dealer
        self.hand_index = hand_index
        self.speed = hand_index >= rules.n_bidding_hands
        self.hands = [sorted(h) for h in hands]
        self.initial_hands = [list(h) for h in self.hands]

        self.bids = [None] * 4          # None, "pass", "dash" or (n, suit)
        self.dashed = [False] * 4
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

        first = (dealer + 1) % 4
        if self.speed:
            self.trump = rules.speed_trumps[hand_index - rules.n_bidding_hands]
            self.phase = CALLING
            self.call_order = [(first + i) % 4 for i in range(4)]
            self.last_caller = self.call_order[-1]
            self._call_pos = 0
            self.current = self.call_order[0]
        else:
            self.phase = BIDDING
            self._bid_order = [(first + i) % 4 for i in range(4)]
            self._bid_pos = 0
            self.current = self._bid_order[0]

    # ------------------------------------------------------------------ queries
    @property
    def done(self):
        return self.phase in (DONE, REDEAL)

    def call_cap(self):
        if self.speed:
            return 13
        return self.bids[self.declarer][0]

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
        if self.phase == BIDDING:
            return _BIDS_WITH_DASH if sum(self.dashed) < self.rules.max_dashes else _BIDS_NO_DASH
        if self.phase == CALLING:
            cap = self.call_cap()
            ks = list(range(cap + 1))
            if self.current == self.last_caller:
                ks = [k for k in ks if self.total_called() + k != 13]
            return [A.call_action(k) for k in ks]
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
        if self.phase == BIDDING:
            self._bid(seat, kind, payload)
        elif self.phase == CALLING:
            self._call(seat, payload)
        else:
            self._play(seat, payload)

    def _bid(self, seat, kind, payload):
        if kind == "pass":
            self.bids[seat] = "pass"
        elif kind == "dash":
            self.bids[seat] = "dash"
            self.dashed[seat] = True
        else:
            self.bids[seat] = payload
        self._bid_pos += 1
        if self._bid_pos < 4:
            self.current = self._bid_order[self._bid_pos]
            return
        # Bidding is over: the highest number wins, ties go to the higher suit,
        # and an exact tie goes to whoever bid first.
        best = None
        for s in self._bid_order:
            b = self.bids[s]
            if isinstance(b, tuple) and (best is None or b > self.bids[best]):
                best = s
        if best is None:
            self.phase = REDEAL  # nobody made a number bid
            self.current = None
            return
        self.declarer = best
        n, suit = self.bids[best]
        self.trump = suit
        self.estimates[best] = n
        for s in range(4):
            if self.dashed[s]:
                self.estimates[s] = 0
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


def score_hand(estimates, tricks_won, declarer, dashed, last_caller, rules: Rules = DEFAULT_RULES):
    total = sum(estimates)
    distance = abs(total - 13)
    top = estimates[declarer]
    made = [estimates[s] == tricks_won[s] for s in range(4)]
    info = {"made": made, "total_called": total, "over": total > 13, "saydeh": not any(made)}
    if info["saydeh"]:
        return [0, 0, 0, 0], info

    def pick(pair, ok):
        return pair[0] if ok else pair[1]

    scores = []
    for s in range(4):
        est, ok = estimates[s], made[s]
        base = est if ok else -abs(est - tricks_won[s])
        if dashed[s]:
            bonus = pick(rules.dash, ok) + (pick(rules.dash_under, ok) if total < 13 else 0)
        elif s == declarer:
            bonus = pick(rules.declarer, ok)
        else:
            is_with = est == top
            if s == last_caller and distance >= rules.double_risk_distance:
                bonus = pick(rules.double_risk_with if is_with else rules.double_risk, ok)
            elif s == last_caller and distance >= rules.risk_distance:
                bonus = pick(rules.risk_with if is_with else rules.risk, ok)
            else:
                bonus = pick(rules.with_ if is_with else rules.plain, ok)
        scores.append(base + bonus)

    if sum(made) == 1:
        scores[made.index(True)] += rules.only_winner
    elif sum(made) == 3:
        scores[made.index(False)] += rules.only_loser
    if max(estimates) >= rules.big_call:
        scores = [x * rules.big_call_multiplier for x in scores]
    return scores, info


class Game:
    """A full game: 18 scored hands, rotating dealer, Sa'aydeh multipliers.

    A hand where nobody bids a number is re-dealt by the next dealer and does
    not count toward the 18.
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
        self.hand_log = []   # per scored hand: dict with estimates, tricks, scores, multiplier
        self.redeals = 0
        self.hand = self._new_hand()

    def _new_hand(self):
        return Hand(deal(self.rng), dealer=self.dealer, hand_index=self.hand_index, rules=self.rules)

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
        if self.hand.phase == REDEAL:
            self.redeals += 1
            self.dealer = (self.dealer + 1) % 4
            self.hand = self._new_hand()
            return None
        if self.hand.phase != DONE:
            return None
        raw, info = self.hand.scores()
        applied = [x * self.multiplier for x in raw]
        self.hand_log.append({"hand": self.hand_index, "estimates": list(self.hand.estimates),
                              "tricks": list(self.hand.tricks_won), "declarer": self.hand.declarer,
                              "trump": self.hand.trump, "multiplier": self.multiplier,
                              "scores": applied, **info})
        self.totals = [t + x for t, x in zip(self.totals, applied)]
        self.multiplier = self.multiplier * self.rules.saydeh_multiplier if info["saydeh"] else 1
        self.hand_index += 1
        self.dealer = (self.dealer + 1) % 4
        if not self.done:
            self.hand = self._new_hand()
        return applied

    def winner(self):
        assert self.done
        return max(range(4), key=lambda s: self.totals[s])
