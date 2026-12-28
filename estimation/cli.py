"""Play a game in the terminal against three bots.

    uv run python -m estimation.cli            # full 18-hand game against HeuristicBot
    uv run python -m estimation.cli --hands 3 --bot random --seed 7
"""

import argparse

from . import actions as A
from .bots import HeuristicBot, RandomBot
from .cards import SUIT_SYMBOLS, card_str
from .engine import Game, PLAYING


def show(hand, seat):
    print()
    trump = "not chosen" if hand.trump is None else SUIT_SYMBOLS[hand.trump]
    print(f"Hand {hand.hand_index + 1}{' (speed)' if hand.speed else ''} | trump {trump} | phase {hand.phase}")
    print("Your cards:", " ".join(card_str(c) for c in hand.hands[seat]))
    for s in range(4):
        who = "You" if s == seat else f"Bot {s}"
        print(f"  {who}: {'Dash' if hand.dashed[s] else 'bid ' + str(hand.bids[s])}{' (passed)' if hand.passed[s] else ''}, call {hand.estimates[s]}, tricks {hand.tricks_won[s]}")
    if hand.phase == PLAYING and hand.trick:
        print("On the table:", ", ".join(f"{'You' if s == seat else 'Bot ' + str(s)} {card_str(c)}"
                                          for s, c in hand.trick))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=18)
    ap.add_argument("--bot", choices=["heuristic", "random"], default="heuristic")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    game = Game(seed=args.seed, n_hands=args.hands)
    bots = {s: (HeuristicBot() if args.bot == "heuristic" else RandomBot(s)) for s in (1, 2, 3)}
    me = 0
    while not game.done:
        hand = game.hand
        if game.current == me:
            show(hand, me)
            legal = hand.legal_actions()
            for i, a in enumerate(legal):
                print(f"  [{i}] {A.action_str(a)}", end="\n" if (i + 1) % 6 == 0 else "   ")
            print()
            while True:
                try:
                    choice = legal[int(input("Your move: "))]
                    break
                except (ValueError, IndexError):
                    print("Pick one of the numbers shown.")
        else:
            choice = bots[game.current].act(hand, game.current)
            print(f"Bot {game.current}: {A.action_str(choice)}")
        before = game.hand
        scores = game.step(choice)
        if scores is not None:
            print(f"\nHand over. Calls {before.estimates}, tricks {before.tricks_won}, scores {scores}")
            print("Totals:", game.totals)
    print("\nFinal totals:", game.totals, "| winner:", "You" if game.winner() == me else f"Bot {game.winner()}")


if __name__ == "__main__":
    main()
