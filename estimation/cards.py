"""Cards, suits and the integer encodings used everywhere in the engine.

A card is an int in 0..51: ``card = suit * 13 + rank``.
Ranks go 0 (two) .. 12 (ace). Suits are ordered by their bidding rank,
lowest first, and No Trump sits above them as suit index 4.
"""

CLUBS, DIAMONDS, HEARTS, SPADES, NO_TRUMP = 0, 1, 2, 3, 4
SUITS = "CDHS"
SUIT_NAMES = ["Clubs", "Diamonds", "Hearts", "Spades", "No Trump"]
SUIT_SYMBOLS = ["♣", "♦", "♥", "♠", "NT"]
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
N_CARDS = 52


def suit_of(card: int) -> int:
    return card // 13


def rank_of(card: int) -> int:
    return card % 13


def make_card(rank: str, suit: str) -> int:
    """make_card('A', 'S') -> ace of spades."""
    return SUITS.index(suit) * 13 + RANKS.index(rank)


def card_str(card: int) -> str:
    return RANKS[rank_of(card)] + SUITS[suit_of(card)]


def parse_card(text: str) -> int:
    """parse_card('10H') -> ten of hearts."""
    text = text.strip().upper()
    return make_card(text[:-1], text[-1])


def deal(rng) -> list:
    """Shuffle a fresh deck and return four sorted 13-card hands."""
    deck = list(range(N_CARDS))
    rng.shuffle(deck)
    return [sorted(deck[i * 13:(i + 1) * 13]) for i in range(4)]
