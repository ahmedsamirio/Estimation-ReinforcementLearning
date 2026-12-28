"""Scoring values and rule switches, kept in one place so variants are easy.

Point values come from Pocket Estimation's scoring table and Jawaker's rules
page. Details they leave open (Triple Risk, Super Call, limits on zero calls)
follow Koutchina; RULES.md lists which source settles what.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    n_hands: int = 18           # hands per game
    n_bidding_hands: int = 13   # hands 1..13 have an auction; the rest are speed hands
    max_zeros: int = 2          # players on zero per hand, Dash Calls and calls of 0 together

    # A made call scores the call plus `made`; a miss loses `missed` plus the
    # tricks it was off by. Dash Calls have their own flat scores below.
    made: int = 10
    missed: int = 10
    caller: int = 10            # added or lost by the declarer, and by a With
    risk: int = 10              # added or lost per Risk level by the last caller
    risk_distance: int = 2      # each 2 tricks between the total and 13 is one Risk level
    max_risk: int = 3           # Triple Risk
    dash_over: int = 25         # Dash Call, flat, when the calls total over 13
    dash_under: int = 33        # Dash Call, flat, when they total under 13
    only_winner: int = 10
    only_loser: int = -10

    # In a speed hand a call of at least this many may also change the trump.
    super_call: int = 8

    # A hand nobody makes (Sa'aydeh), or an auction where everybody passes,
    # multiplies the next hand by this, up to the maximum.
    saydeh_multiplier: int = 2
    max_multiplier: int = 4

    # Trump for speed hands 14..18, in order: NT, spades, hearts, diamonds, clubs.
    speed_trumps: tuple = (4, 3, 2, 1, 0)


DEFAULT_RULES = Rules()
