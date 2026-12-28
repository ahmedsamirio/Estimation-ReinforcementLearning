# Rules implemented by the v2 engine

The engine follows Jawaker's Estimation rules, with the auction from Pocket
Estimation. Neither publishes everything, so the last section lists which
source settles each detail. Every number below lives in `estimation/rules.py`.

## Table and deal
- 4 players, no partners, one 52-card deck, 13 cards each.
- Cards rank 2 (low) to A (high). For bidding, suits rank Clubs < Diamonds < Hearts < Spades < No Trump.
- Play moves to the next seat (`(seat + 1) % 4`), which stands for counter-clockwise.
- A game is 18 hands. The previous hand's declarer acts first; in the first hand it is the seat after the dealer.

## Hands 1 to 13: Dash Calls and the auction
- Before any bidding, each player in turn may make a **Dash Call** (aim to win no tricks). A Dash player sits out the auction and the calling.
- The others then bid in an ascending auction: **bid** 4 to 13 tricks with a trump suit or No Trump, or **pass**. A bid must beat the highest so far by number, or by suit at the same number. A player who has been outbid may raise again; a pass is final.
- When everyone else has passed, the highest bidder is the declarer. Their suit is trump and their number is their call.
- If everybody passes, the hand is over: nobody scores, it counts as one of the 18, and the next hand is doubled as after a Sa'aydeh.

## Calling
- After the declarer, the other non-Dash players call in turn, from 0 up to the declarer's number.
- At most 2 players per hand may be on zero, counting Dash Calls and calls of 0 together.
- Calling the declarer's number is **With**.
- The last caller may not make the total of all calls equal 13, and carries the **Risk**: one level for each 2 tricks between the total and 13, up to Triple Risk.

## Hands 14 to 18: speed hands
- No Dash Calls and no auction. Trump is fixed: No Trump, Spades, Hearts, Diamonds, Clubs.
- Everyone calls 0 to 13 in turn; the zero limit and the "can't make 13" rule still apply.
- **Super Call:** a call of 8 or more may also name a new trump. A later Super Call has to be for a higher number. Calls already made stand.
- The first player to call the highest number is treated as the declarer and leads. If that is also the last caller, they carry both the declarer and the Risk points.

## Play
- The declarer leads the first trick. Players must follow the led suit if they can; otherwise any card, trump included.
- The highest trump wins; with no trump in the trick, the highest card of the led suit wins. The winner leads next.

## Scoring (per hand)
These add up:

| Part | Made | Missed |
|---|---|---|
| Everyone except Dash Calls | your call + 10 | −10, minus the tricks you were off by |
| Declarer, or With | +10 | −10 |
| Risk: last caller, total 2–3 from 13 | +10 | −10 |
| Double Risk: total 4–5 from 13 | +20 | −20 |
| Triple Risk: total 6 or more from 13 | +30 | −30 |
| Only player to make it / only player to miss | +10 | −10 |

A Dash Call scores a flat ±25 when the calls total over 13 and ±33 when they total under, plus the only-winner or only-loser points.

**Sa'aydeh:** if nobody makes their call, nobody scores and the next hand is doubled. A second one in a row makes it ×4, which is the most it can be.

## Where each rule comes from
- [Jawaker](https://blog.jawaker.com/en/estimation-rules-en/): the scores for a made call, declarer, With, Risk and Dash Call; Sa'aydeh at ×2 and ×4; who acts first; the zero limit; Super Call at 8 or more.
- [Pocket Estimation](https://blog.pocketestimation.com/en-how-to-play-estimation/): raising in the auction, Dash Calls before it, a hand everybody passes being "skipped" with the next one doubled, and the 10 points a missed call costs. Its [scoring table](https://static.wixstatic.com/media/6ef366_a8a2e833139a4c7b89f62861068a2f52~mv2.jpg) charges 10 plus the "tricks amount"; Jawaker and Koutchina charge only the tricks off by. Ahmed chose Pocket Estimation's version on 2026-12-28, and confirmed that a skipped hand uses up one of the 18.
- [Koutchina](https://koutchina.app/en/tools/estimation-calculator): the Risk ranges and Triple Risk, flat Dash Call scores, the ×4 maximum, no Dash Call in speed hands, how Super Calls override each other.
- Our own reading: "tricks amount" in a miss means the tricks you were off by, a Dash Call's 25 or 33 has no further 10 on top, a pass is final, a Super Call has to change the trump, and declarer and Risk points add up in speed hands.

"Avoid" (announcing a void suit) is only a reminder at the table, so the engine doesn't have an action for it. It does track shown voids.
