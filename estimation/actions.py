"""One flat integer action space for every phase of the game.

    0            PASS              (no Dash Call, or out of the auction)
    1            DASH              (Dash Call, before the auction: aim to win no tricks)
    2  .. 51     BID n of suit s   (n in 4..13, s in C, D, H, S, NT); in a speed
                                   hand, a Super Call: call n and make s trump
    52 .. 65     CALL k            (estimate k tricks, k in 0..13)
    66 .. 117    PLAY card c       (c in 0..51)

The engine always exposes the legal subset, so an agent can mask the rest.
"""

from .cards import SUIT_SYMBOLS, card_str

PASS = 0
DASH = 1
BID_OFFSET = 2
MIN_BID, MAX_BID = 4, 13
N_BID_SUITS = 5
CALL_OFFSET = BID_OFFSET + (MAX_BID - MIN_BID + 1) * N_BID_SUITS  # 52
PLAY_OFFSET = CALL_OFFSET + 14  # 66
N_ACTIONS = PLAY_OFFSET + 52  # 118


def bid_action(n: int, suit: int) -> int:
    assert MIN_BID <= n <= MAX_BID and 0 <= suit < N_BID_SUITS
    return BID_OFFSET + (n - MIN_BID) * N_BID_SUITS + suit


def call_action(k: int) -> int:
    assert 0 <= k <= 13
    return CALL_OFFSET + k


def play_action(card: int) -> int:
    assert 0 <= card < 52
    return PLAY_OFFSET + card


def decode(action: int):
    """Return a (kind, payload) tuple for an action id."""
    if action == PASS:
        return ("pass", None)
    if action == DASH:
        return ("dash", None)
    if BID_OFFSET <= action < CALL_OFFSET:
        i = action - BID_OFFSET
        return ("bid", (MIN_BID + i // N_BID_SUITS, i % N_BID_SUITS))
    if CALL_OFFSET <= action < PLAY_OFFSET:
        return ("call", action - CALL_OFFSET)
    if PLAY_OFFSET <= action < N_ACTIONS:
        return ("play", action - PLAY_OFFSET)
    raise ValueError(f"unknown action {action}")


def action_str(action: int) -> str:
    kind, payload = decode(action)
    if kind == "bid":
        return f"bid {payload[0]} {SUIT_SYMBOLS[payload[1]]}"
    if kind == "call":
        return f"call {payload}"
    if kind == "play":
        return f"play {card_str(payload)}"
    return kind
