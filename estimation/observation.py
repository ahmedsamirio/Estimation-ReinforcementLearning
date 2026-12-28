"""Turn the game into a fixed-size vector for one seat, from that seat's view.

Only information that seat could know is encoded: its own hand, everything
played face up, the public bids, calls and tricks, and suits other players
have shown they're out of. Other seats are listed relative to the viewer
(0 = me, 1 = next to play after me, 2 = across, 3 = the seat before me).

The layout is versioned (`OBS_VERSION`) and written out section by section
in docs/ENV.md, so the same vector can be rebuilt in JavaScript for a policy
running in the browser. tests/fixtures/obs_golden.json pins the exact values.
"""

import math

import numpy as np

from . import actions as A
from .cards import suit_of
from .engine import BIDDING, CALLING, DASHING, PLAYING

OBS_VERSION = 4

# Layout: (name, size). Offsets follow in this order.
_SECTIONS = [
    ("hand", 52),              # my cards
    ("played_by", 4 * 52),     # cards each relative seat has played this hand (current trick included)
    ("trick", 4 * 52),         # cards on the table now, by relative seat
    ("phase", 4),              # dash calls, bidding, calling, playing
    ("trump", 6),              # C, D, H, S, NT, not chosen yet
    ("led", 5),                # led suit C, D, H, S or none
    ("bid_number", 4),         # latest bid (or Super Call) number /13, by relative seat; kept after a pass
    ("bid_suit", 4 * 5),       # bid suit one-hot, by relative seat
    ("bid_kind", 4 * 4),       # flags: nothing yet, passed, dash, has bid (a seat can be both passed and has bid)
    ("estimate", 4),           # call /13, 0 when not called yet
    ("has_called", 4),
    ("tricks", 4),             # tricks won /13
    ("declarer", 4),
    ("last_caller", 4),
    ("to_play", 4),            # seat to act (always me when this is used to act)
    ("voids", 4 * 4),          # relative seat x suit, shown by not following
    ("totals", 4),             # game score /100
    ("hand_index", 1),         # hand number in the game (0..17) /18
    ("speed", 1),              # 1 in speed hands 14..18
    ("multiplier", 1),         # log2 of the Sa'aydeh multiplier /4
    ("total_called", 1),       # sum of calls so far /13
    # added in version 2
    ("first", 4),              # seat that acts first in the hand, by relative seat (replaced dealer in version 3)
    ("need", 4),               # call minus tricks won /13, for seats that have called
    ("call_cap", 1),           # most a non-declarer may call /13 (declarer's number, 13 in speed hands)
    # added in version 4: the order things happened in
    ("bids_made", 4 * 50),     # every bid or Super Call so far, by relative seat; bids only go up, so this gives their order
    ("passed_at", 4),          # highest bid on the table when the seat passed: (its place among the 50 bids + 1) /50
    ("trick_of", 52),          # number of the trick a card was played in (1..13) /13, 0 when not played
    ("leaders", 13 * 4),       # who led each trick so far, current one included, by relative seat
    # also version 4: the same numbers as estimate and need, one input per value, which networks learn from far more easily
    ("call_is", 4 * 14),       # call 0..13, by relative seat, for seats that have called
    ("need_is", 4 * 8),        # tricks still needed: over the call, 0, 1, .. 5, 6 or more
]
OFFSETS = {}
_o = 0
for _name, _n in _SECTIONS:
    OFFSETS[_name] = (_o, _o + _n)
    _o += _n
OBS_SIZE = _o
SECTIONS = tuple(_SECTIONS)

_O = {k: v[0] for k, v in OFFSETS.items()}
_N_BIDS = A.CALL_OFFSET - A.BID_OFFSET
_PHASE = {DASHING: 0, BIDDING: 1, CALLING: 2, PLAYING: 3}


def encode(game_or_hand, seat, totals=None, multiplier=1, out=None):
    """Encode for `seat`. Accepts a Game, or a bare Hand plus game totals.

    `out` may be a float32 array of OBS_SIZE to fill in place (it is cleared).
    """
    hand = getattr(game_or_hand, "hand", game_or_hand)
    if hasattr(game_or_hand, "totals"):
        totals, multiplier = game_or_hand.totals, game_or_hand.multiplier
    totals = totals or (0, 0, 0, 0)
    if out is None:
        v = np.zeros(OBS_SIZE, dtype=np.float32)
    else:
        v = out
        v.fill(0.0)
    O = _O
    ones = [O["hand"] + c for c in hand.hands[seat]]   # positions set to 1.0
    vi, vv = [], []                                       # other positions and values

    for r in range(4):
        s = (seat + r) % 4
        o = O["played_by"] + r * 52
        ones += [o + c for c in hand.played[s]]
        b = hand.bids[s]
        if hand.passed[s]:
            ones.append(O["bid_kind"] + r * 4 + 1)
        elif hand.dashed[s]:
            ones.append(O["bid_kind"] + r * 4 + 2)
        elif b is None:
            ones.append(O["bid_kind"] + r * 4)
        if b is not None:
            ones.append(O["bid_kind"] + r * 4 + 3)
            ones.append(O["bid_suit"] + r * 5 + b[1])
            vi.append(O["bid_number"] + r)
            vv.append(b[0] / 13)
        est = hand.estimates[s]
        if est is not None:
            need = est - hand.tricks_won[s]
            ones += [O["has_called"] + r, O["call_is"] + r * 14 + est,
                     O["need_is"] + r * 8 + min(max(need, -1), 6) + 1]
            vi += [O["estimate"] + r, O["need"] + r]
            vv += [est / 13, need / 13]
        vi.append(O["tricks"] + r)
        vv.append(hand.tricks_won[s] / 13)
        if hand.declarer == s:
            ones.append(O["declarer"] + r)
        if hand.last_caller == s:
            ones.append(O["last_caller"] + r)
        if hand.current == s:
            ones.append(O["to_play"] + r)
        if hand.first == s:
            ones.append(O["first"] + r)
        vo = hand.voids[s]
        for suit in range(4):
            if vo[suit]:
                ones.append(O["voids"] + r * 4 + suit)
        vi.append(O["totals"] + r)
        vv.append(totals[s] / 100)

    # Order of the bidding. The first four actions of a bidding hand are the Dash Call round.
    high = 0
    for s, a in (hand.history[:4] if hand.speed else hand.history[4:]):
        r = (s - seat) % 4
        if a == A.PASS:
            vi.append(O["passed_at"] + r)
            vv.append(high / _N_BIDS)
        elif a < A.CALL_OFFSET:
            high = a - A.BID_OFFSET + 1
            ones.append(O["bids_made"] + r * _N_BIDS + high - 1)
        elif not hand.speed:
            break

    # Order of play.
    for t, (leader, cards, _) in enumerate(hand.tricks):
        ones.append(O["leaders"] + t * 4 + (leader - seat) % 4)
        for _, c in cards:
            vi.append(O["trick_of"] + c)
            vv.append((t + 1) / 13)
    t = len(hand.tricks)
    if hand.leader is not None and t < 13:
        ones.append(O["leaders"] + t * 4 + (hand.leader - seat) % 4)
        for _, c in hand.trick:
            vi.append(O["trick_of"] + c)
            vv.append((t + 1) / 13)

    o = O["trick"]
    ones += [o + ((s - seat) % 4) * 52 + c for s, c in hand.trick]
    ones.append(O["phase"] + _PHASE.get(hand.phase, 3))
    ones.append(O["trump"] + (5 if hand.trump is None else hand.trump))
    ones.append(O["led"] + (4 if not hand.trick else suit_of(hand.trick[0][1])))
    if hand.speed:
        ones += [O["speed"], O["call_cap"]]
    elif hand.declarer is not None:
        vi.append(O["call_cap"])
        vv.append(hand.bids[hand.declarer][0] / 13)
    vi += [O["hand_index"], O["multiplier"], O["total_called"]]
    vv += [hand.hand_index / hand.rules.n_hands,
           math.log2(multiplier) / 4 if multiplier > 0 else 0.0,
           hand.total_called() / 13]
    v[ones] = 1.0
    v[vi] = vv
    return v


def describe(v):
    """Readable dict of the non-zero parts of an encoded vector, for debugging."""
    out = {}
    for name, (a, b) in OFFSETS.items():
        nz = {int(i): float(v[a + i]) for i in np.flatnonzero(v[a:b])}
        if nz:
            out[name] = nz
    return out
