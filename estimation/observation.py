"""Turn the game into a fixed-size vector for one seat, from that seat's view.

Only information that seat could know is encoded: its own hand, everything
played face up, the public bids, calls and tricks, and suits other players
have shown they're out of. Other seats are listed relative to the viewer
(0 = me, 1 = next to play after me, ...).
"""

import numpy as np

from .cards import suit_of
from .engine import BIDDING, CALLING, PLAYING

# Layout (offsets into the vector).
_SECTIONS = [
    ("hand", 52),
    ("played_by", 4 * 52),     # cards each relative seat has played, this hand
    ("trick", 4 * 52),         # cards on the table now, by relative seat
    ("phase", 3),
    ("trump", 6),              # C, D, H, S, NT, not chosen yet
    ("led", 5),                # led suit C, D, H, S or none
    ("bid_number", 4),         # /13, by relative seat
    ("bid_suit", 4 * 5),
    ("bid_kind", 4 * 4),       # not yet, pass, dash, number
    ("estimate", 4),           # /13, 0 when not called yet
    ("has_called", 4),
    ("tricks", 4),             # /13
    ("declarer", 4),
    ("last_caller", 4),
    ("to_play", 4),            # seat to act (always me when this is used to act)
    ("voids", 4 * 4),
    ("totals", 4),             # game score /100
    ("hand_index", 1),         # /18
    ("speed", 1),
    ("multiplier", 1),
    ("total_called", 1),       # /13
]
OFFSETS = {}
_o = 0
for _name, _n in _SECTIONS:
    OFFSETS[_name] = (_o, _o + _n)
    _o += _n
OBS_SIZE = _o


def encode(game_or_hand, seat, totals=None, multiplier=1, n_hands=18):
    """Encode for `seat`. Accepts a Game or a bare Hand."""
    hand = getattr(game_or_hand, "hand", game_or_hand)
    if hasattr(game_or_hand, "totals"):
        totals, multiplier, n_hands = game_or_hand.totals, game_or_hand.multiplier, game_or_hand.n_hands
    totals = totals or [0, 0, 0, 0]
    v = np.zeros(OBS_SIZE, dtype=np.float32)

    def put(name, idx, value=1.0):
        v[OFFSETS[name][0] + idx] = value

    rel = [(seat + i) % 4 for i in range(4)]  # relative index -> absolute seat
    for c in hand.hands[seat]:
        put("hand", c)
    for r, s in enumerate(rel):
        for c in hand.played[s]:
            put("played_by", r * 52 + c)
        b = hand.bids[s]
        if b is None:
            put("bid_kind", r * 4 + 0)
        elif b == "pass":
            put("bid_kind", r * 4 + 1)
        elif b == "dash":
            put("bid_kind", r * 4 + 2)
        else:
            put("bid_kind", r * 4 + 3)
            put("bid_number", r, b[0] / 13)
            put("bid_suit", r * 5 + b[1])
        if hand.estimates[s] is not None:
            put("estimate", r, hand.estimates[s] / 13)
            put("has_called", r)
        put("tricks", r, hand.tricks_won[s] / 13)
        if hand.declarer == s:
            put("declarer", r)
        if hand.last_caller == s:
            put("last_caller", r)
        if hand.current == s:
            put("to_play", r)
        for suit in range(4):
            if hand.voids[s][suit]:
                put("voids", r * 4 + suit)
        put("totals", r, totals[s] / 100)
    for s, c in hand.trick:
        put("trick", rel.index(s) * 52 + c)
    put("phase", {BIDDING: 0, CALLING: 1, PLAYING: 2}.get(hand.phase, 2))
    put("trump", 5 if hand.trump is None else hand.trump)
    put("led", 4 if not hand.trick else suit_of(hand.trick[0][1]))
    put("hand_index", 0, hand.hand_index / n_hands)
    put("speed", 0, float(hand.speed))
    put("multiplier", 0, float(multiplier))
    put("total_called", 0, hand.total_called() / 13)
    return v
