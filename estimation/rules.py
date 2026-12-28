"""Scoring values and rule switches, kept in one place so variants are easy.

The defaults follow the full Estimation rule set (18 hands, minimum bid 4,
Dash, With, Risk and Double Risk, Sa'aydeh). Jawaker's own rules page uses
the same structure but leaves several values out, so anything it doesn't
state is filled from that fuller rule set and documented in RULES.md.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    n_hands: int = 18           # hands per game
    n_bidding_hands: int = 13   # hands 1..13 have bidding; the rest are speed hands
    max_dashes: int = 2

    # Bonus (made, missed) pairs, added to the base score.
    declarer: tuple = (20, -10)
    dash: tuple = (25, -25)
    dash_under: tuple = (8, -8)     # extra for a Dash when total calls are under 13 (33 in all)
    with_: tuple = (20, -10)        # calling the declarer's number
    plain: tuple = (10, 0)          # any other exact call
    risk: tuple = (20, -10)
    risk_with: tuple = (30, -20)
    double_risk: tuple = (30, -20)
    double_risk_with: tuple = (40, -30)
    only_winner: int = 10
    only_loser: int = -10

    # The last caller is in Risk when the total of calls is at least this far
    # from 13, and in Double Risk at the second threshold.
    risk_distance: int = 2
    double_risk_distance: int = 4

    # Any call of 8 or more doubles every score of that hand.
    big_call: int = 8
    big_call_multiplier: int = 2

    # When nobody makes their call (Sa'aydeh), the hand scores nothing and
    # the next scored hand is multiplied by this (and again if it repeats).
    saydeh_multiplier: int = 2

    # Trump for speed hands 14..18, in order: NT, spades, hearts, diamonds, clubs.
    speed_trumps: tuple = (4, 3, 2, 1, 0)


DEFAULT_RULES = Rules()
