"""PettingZoo AEC version of the game, for tools that speak PettingZoo.

Needs pettingzoo, which `uv sync` installs (gymnasium comes with it). The rest of the
package does not. Follows the PettingZoo "classic" card-game convention:

    from estimation.pz_env import env
    e = env(n_hands=1)
    e.reset(seed=0)
    for agent in e.agent_iter():
        obs, reward, termination, truncation, info = e.last()
        if termination or truncation:
            action = None
        else:
            action = int(np.random.choice(np.flatnonzero(obs["action_mask"])))
        e.step(action)

Each observation is {"observation": float32[OBS_SIZE], "action_mask": int8[118]};
the mask is all zeros for seats that are not to act. Rewards follow
selfplay.hand_rewards and land on all four seats when a hand ends.
"""

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers

from .actions import N_ACTIONS
from .engine import Game
from .observation import OBS_SIZE, encode
from .rules import DEFAULT_RULES
from .selfplay import hand_rewards


def env(**kwargs):
    e = raw_env(**kwargs)
    e = wrappers.TerminateIllegalWrapper(e, illegal_reward=-1)
    e = wrappers.AssertOutOfBoundsWrapper(e)
    e = wrappers.OrderEnforcingWrapper(e)
    return e


class raw_env(AECEnv):
    metadata = {"render_modes": ["human"], "name": "estimation_v2", "is_parallelizable": False}

    def __init__(self, n_hands=1, start_hand=0, reward="relative", reward_scale=1.0,
                 rules=DEFAULT_RULES, render_mode=None):
        super().__init__()
        self.n_hands, self.start_hand, self.rules = n_hands, start_hand, rules
        self.reward_mode, self.reward_scale = reward, reward_scale
        self.render_mode = render_mode
        self.possible_agents = [f"seat_{i}" for i in range(4)]
        self._seat = {a: i for i, a in enumerate(self.possible_agents)}
        obs_space = spaces.Dict({
            "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_SIZE,), dtype=np.float32),
            "action_mask": spaces.Box(low=0, high=1, shape=(N_ACTIONS,), dtype=np.int8),
        })
        self.observation_spaces = {a: obs_space for a in self.possible_agents}
        self.action_spaces = {a: spaces.Discrete(N_ACTIONS) for a in self.possible_agents}
        self.game = None

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observe(self, agent):
        seat = self._seat[agent]
        mask = np.zeros(N_ACTIONS, dtype=np.int8)
        if not self.game.done and self.game.current == seat:
            mask[self.game.legal_actions()] = 1
        return {"observation": encode(self.game, seat), "action_mask": mask}

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, self.rules.n_hands - self.n_hands + 1)) \
            if self.start_hand == "random" else self.start_hand
        self.game = Game(seed=int(rng.integers(2 ** 63)), rules=self.rules, n_hands=self.n_hands,
                         dealer=int(rng.integers(4)), start_hand=start)
        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.agent_selection = self.possible_agents[self.game.current]

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        self._cumulative_rewards[agent] = 0.0
        scores = self.game.step(int(action))
        self.rewards = {a: 0.0 for a in self.agents}
        if scores is not None:
            r = hand_rewards(scores, self.reward_mode, self.reward_scale)
            for a in self.agents:
                self.rewards[a] = float(r[self._seat[a]])
        if self.game.done:
            for a in self.agents:
                self.terminations[a] = True
                self.infos[a] = {"totals": list(self.game.totals)}
        else:
            self.agent_selection = self.possible_agents[self.game.current]
        self._accumulate_rewards()
        if self.render_mode == "human":
            self.render()

    def render(self):
        h = self.game.hand
        print(f"hand {h.hand_index + 1} {h.phase} seat {h.current} totals {self.game.totals}")

    def close(self):
        pass
