"""A small turn-based multi-agent environment for self-play.

    env = EstimationEnv(n_hands=1)          # 1 = train on single hands, 18 = full games
    obs, info = env.reset(seed=0)
    while True:
        a = policy(obs, info["legal_mask"])  # info["current_player"] says whose turn it is
        obs, rewards, done, info = env.step(a)
        if done:
            break

`obs` is always from the point of view of the seat that must act next.
`rewards` is a length-4 array; it is non-zero only on the step that ends a
hand, where it holds each seat's score for that hand. No dependencies beyond
numpy, so it can be wrapped for PettingZoo or Gymnasium later.
"""

import numpy as np

from .actions import N_ACTIONS
from .engine import Game
from .observation import OBS_SIZE, encode
from .rules import DEFAULT_RULES


class EstimationEnv:
    n_actions = N_ACTIONS
    obs_size = OBS_SIZE

    def __init__(self, n_hands=18, rules=DEFAULT_RULES):
        self.n_hands = n_hands
        self.rules = rules
        self.game = None

    def reset(self, seed=None):
        self.game = Game(seed=seed, rules=self.rules, n_hands=self.n_hands)
        return self._obs(), self._info()

    def step(self, action):
        scores = self.game.step(int(action))
        rewards = np.zeros(4, dtype=np.float32) if scores is None else np.asarray(scores, dtype=np.float32)
        done = self.game.done
        obs = np.zeros(OBS_SIZE, dtype=np.float32) if done else self._obs()
        return obs, rewards, done, self._info()

    def observe(self, seat):
        return encode(self.game, seat)

    def _obs(self):
        return encode(self.game, self.game.current)

    def _info(self):
        g = self.game
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[g.legal_actions()] = True
        return {"current_player": g.current, "legal_mask": mask, "phase": None if g.done else g.hand.phase,
                "hand_index": g.hand_index, "totals": list(g.totals)}
