# Rules implemented by the v2 engine

The engine follows Jawaker's Estimation rules. Jawaker's rules page leaves
several details out (minimum bid, exact Risk rule, most bonus values), so
those come from the fuller published Estimation rule set, which also matches
the scoring in the 2019 version of this repo. Every number below lives in
`estimation/rules.py`, so a house-rules variant is one `Rules(...)` away.

## Table and deal
- 4 players, no partners, one 52-card deck, 13 cards each.
- Cards rank 2 (low) to A (high). For bidding, suits rank Clubs < Diamonds < Hearts < Spades < No Trump.
- Play moves to the next seat (`(seat + 1) % 4`), which stands for counter-clockwise.
- A game is 18 scored hands. The dealer moves one seat each hand.

## Hands 1 to 13: bidding
- Starting with the seat after the dealer, each player acts once: **Pass**, **Dash** (aim to win no tricks), or **bid** 4 to 13 tricks with a trump suit or No Trump.
- At most 2 Dashes per hand.
- The highest number wins and becomes the declarer; ties go to the higher suit, and an exact tie goes to whoever bid first. The declarer's suit is trump and their number is their call.
- If nobody bids a number, the hand is re-dealt by the next dealer and does not count toward the 18.

## Calling
- After the declarer, the other non-Dash players call in turn, from 0 up to the declarer's number. Dash players are fixed at 0.
- Calling the declarer's number is **With**.
- The last caller may not make the total of all calls equal 13. If the total ends at least 2 away from 13 the last caller is in **Risk**, and at least 4 away in **Double Risk**.

## Hands 14 to 18: speed hands
- No bidding. Trump is fixed: No Trump, Spades, Hearts, Diamonds, Clubs.
- Everyone calls 0 to 13 in turn from the seat after the dealer; the last caller still can't make 13.
- The first player to call the highest number is treated as the declarer and leads.

## Play
- The declarer leads the first trick. Players must follow the led suit if they can; otherwise any card, trump included.
- The highest trump wins; with no trump in the trick, the highest card of the led suit wins. The winner leads next.

## Scoring (per hand)
Base: your call if you hit it exactly, otherwise minus the number of tricks you were off by. Then add one bonus:

| Situation | Made | Missed |
|---|---|---|
| Declarer | +20 | −10 |
| Dash | +25 | −25 |
| Dash, when total calls are under 13 (extra, 33 in all) | +8 | −8 |
| With (calling the declarer's number) | +20 | −10 |
| Risk (last caller, total 2+ from 13) | +20 | −10 |
| Risk and With | +30 | −20 |
| Double Risk (total 4+ from 13) | +30 | −20 |
| Double Risk and With | +40 | −30 |
| Any other call | +10 | 0 |

Then:
- The only player to make their call: +10. The only player to miss (three made it): −10.
- If anyone called 8 or more, every score for the hand is doubled.
- **Sa'aydeh:** if nobody makes their call, nobody scores and the next scored hand is doubled (and doubled again if it repeats).

## Not modelled yet
- Announcing a void suit ("Avoid") and asking for a re-deal because of it.
- Super Call (changing the trump in a speed hand with a call of 8 or more), which Jawaker mentions without detail.
- Dash in speed hands.
