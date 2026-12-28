"""Batched four-seat environment for self-play training (numpy only).

Estimation is turn based: at every step exactly one seat acts, and the
scores of a hand land on all four seats at once when its last trick is
played. `SelfPlayVecEnv` runs N games side by side and, at every step,
hands back one decision per game: the observation and legal-action mask of
the seat that must act, which seat that is, and which policy controls it.
With one shared policy in all four seats, every step is one batched forward
pass, which is what masked PPO self-play wants.

    env = SelfPlayVecEnv(num_envs=256, n_hands=1, seed=0)
    obs, mask, seat, pid = env.reset()
    while training:
        actions = policy(obs, mask)                   # one action per game
        obs, mask, seat, pid, rewards, dones, infos = env.step(actions)
        # rewards[i, s]: reward that landed on seat s of game i this step.
        # Add it to the last transition seat s took in game i (see
        # TransitionRecorder). dones[i]: game i ended and was reset.

Seats can be given to other controllers with `seating`: an entry that is an
int is a policy id handled by the caller (0 = the learner; give past
versions their own ids for a league and batch by `pid`); an entry that is a
bot (anything with `.act(hand, seat)`, like RandomBot or HeuristicBot) is
played inside the env and never returned.
"""

import random

import numpy as np

from . import actions as A
from .engine import Game
from .observation import OBS_SIZE, encode
from .rules import DEFAULT_RULES

N_ACTIONS = A.N_ACTIONS
REWARD_MODES = ("score", "relative")


def hand_rewards(scores, mode="relative", scale=1.0):
    """Per-seat rewards for one hand's scores (already multiplied by Sa'aydeh).

    "score":    each seat's own hand score.
    "relative": own score minus the average of the other three, which is
                zero-sum and is the same measure the arena reports.
    """
    s = np.asarray(scores, dtype=np.float32)
    if mode == "relative":
        s = s - (s.sum() - s) / 3.0
    elif mode != "score":
        raise ValueError(f"reward mode must be one of {REWARD_MODES}")
    return s * np.float32(scale)


def legal_mask(game, out=None):
    m = np.zeros(N_ACTIONS, dtype=bool) if out is None else out
    if out is not None:
        m.fill(False)
    m[game.legal_actions()] = True
    return m


class PolicyPlayer:
    """Wraps fn(obs, mask) -> action id so a policy can sit at an arena table
    or be an in-env opponent, next to the bots."""

    def __init__(self, fn):
        self.fn = fn

    def act_game(self, game, seat):
        return int(self.fn(encode(game, seat), legal_mask(game)))

    def act(self, hand, seat):  # bare Hand, no game totals
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[hand.legal_actions()] = True
        return int(self.fn(encode(hand, seat), mask))


def choose(player, game, seat):
    """Ask any player (bot or PolicyPlayer) for an action in a Game."""
    if hasattr(player, "act_game"):
        return player.act_game(game, seat)
    return player.act(game.hand, seat)


def random_masked_policy(rng=None):
    rng = rng or np.random.default_rng()

    def fn(obs, mask):
        return int(rng.choice(np.flatnonzero(mask)))
    return fn


class _Slot:
    __slots__ = ("game", "seating", "returns")


class SelfPlayVecEnv:
    """N Estimation games stepped together, one decision per game per step.

    n_hands:     hands per episode (1 = a single hand, 18 = a full game).
    start_hand:  first hand of each episode, or "random" to sample it so
                 that speed hands (14..18) are trained too.
    reward:      "relative" (zero-sum, default) or "score".
    reward_scale: multiply rewards by this (hand scores run to about +-100).
    seating:     None for one shared policy in every seat, a list of 4
                 entries, or a callable(rng, env_index) -> list of 4,
                 called at every reset (use it to rotate bots and past
                 versions through the seats).
    """

    def __init__(self, num_envs=64, n_hands=1, start_hand=0, reward="relative", reward_scale=1.0,
                 seating=None, rules=DEFAULT_RULES, seed=None):
        if reward not in REWARD_MODES:
            raise ValueError(f"reward must be one of {REWARD_MODES}")
        if start_hand != "random" and not 0 <= start_hand <= rules.n_hands - n_hands:
            raise ValueError("start_hand + n_hands must fit in one game")
        self.num_envs = num_envs
        self.n_hands = n_hands
        self.start_hand = start_hand
        self.reward = reward
        self.reward_scale = reward_scale
        self.seating = seating
        self.rules = rules
        self.rng = random.Random(seed)
        self.slots = [_Slot() for _ in range(num_envs)]
        self._obs = np.zeros((num_envs, OBS_SIZE), dtype=np.float32)
        self._mask = np.zeros((num_envs, N_ACTIONS), dtype=bool)
        self._seat = np.zeros(num_envs, dtype=np.int64)
        self._pid = np.zeros(num_envs, dtype=np.int64)
        self.episodes = 0      # finished episodes, all games
        self.hands_played = 0  # finished hands, all games

    # ------------------------------------------------------------------ setup
    def _seating_for(self, i):
        if self.seating is None:
            return [0, 0, 0, 0]
        s = self.seating(self.rng, i) if callable(self.seating) else self.seating
        s = list(s)
        assert len(s) == 4 and any(isinstance(x, (int, np.integer)) for x in s), \
            "seating needs 4 entries and at least one policy id"
        return s

    def _new_game(self, i):
        slot = self.slots[i]
        start = self.rng.randrange(0, self.rules.n_hands - self.n_hands + 1) \
            if self.start_hand == "random" else self.start_hand
        slot.game = Game(seed=self.rng.getrandbits(63), rules=self.rules, n_hands=self.n_hands,
                         dealer=self.rng.randrange(4), start_hand=start)
        slot.seating = self._seating_for(i)
        slot.returns = np.zeros(4, dtype=np.float32)

    def _apply(self, i, action, rewards):
        """Step game i; add any hand rewards to rewards[i]. True if the game ended."""
        slot = self.slots[i]
        scores = slot.game.step(int(action))
        if scores is not None:
            self.hands_played += 1
            r = hand_rewards(scores, self.reward, self.reward_scale)
            rewards[i] += r
            slot.returns += r
        return slot.game.done

    def _advance_bots(self, i, rewards):
        """Let in-env bots play until a policy seat must act or the game ends."""
        slot = self.slots[i]
        g = slot.game
        while not g.done:
            ctl = slot.seating[g.current]
            if isinstance(ctl, (int, np.integer)):
                return False
            if self._apply(i, choose(ctl, g, g.current), rewards):
                return True
        return True

    def _write(self, i):
        g = self.slots[i].game
        s = g.current
        encode(g, s, out=self._obs[i])
        legal_mask(g, out=self._mask[i])
        self._seat[i] = s
        self._pid[i] = self.slots[i].seating[s]

    def _reset_one(self, i, rewards):
        while True:
            self._new_game(i)
            if not self._advance_bots(i, rewards):
                self._write(i)
                return
            # bots finished a whole episode on their own (only possible with
            # odd seatings); drop it and deal again
            rewards[i] = 0

    # ------------------------------------------------------------------ API
    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        scratch = np.zeros((self.num_envs, 4), dtype=np.float32)
        for i in range(self.num_envs):
            self._reset_one(i, scratch)
        return self._obs.copy(), self._mask.copy(), self._seat.copy(), self._pid.copy()

    def step(self, actions):
        actions = np.asarray(actions)
        assert actions.shape == (self.num_envs,)
        rewards = np.zeros((self.num_envs, 4), dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [None] * self.num_envs
        for i in range(self.num_envs):
            a = int(actions[i])
            if not self._mask[i, a]:
                raise ValueError(f"game {i}: action {A.action_str(a)} is not legal for seat {self._seat[i]}")
            done = self._apply(i, a, rewards) or self._advance_bots(i, rewards)
            if done:
                slot = self.slots[i]
                dones[i] = True
                self.episodes += 1
                infos[i] = {"totals": list(slot.game.totals), "returns": slot.returns.copy(),
                            "seating": slot.seating, "hand_log": slot.game.hand_log}
                # rewards[i] already holds the final hand; the new game's
                # opening bot moves (if any) don't count for anyone.
                self._reset_one(i, np.zeros((self.num_envs, 4), dtype=np.float32))
            else:
                self._write(i)
        return (self._obs.copy(), self._mask.copy(), self._seat.copy(), self._pid.copy(),
                rewards, dones, infos)


class TransitionRecorder:
    """Turns the vec env's one-decision-per-step stream into per-seat
    trajectories with rewards on the right actions.

    A seat's reward arrives on whatever step ends the hand, which is usually
    someone else's move, so it is added to that seat's most recent action.
    When a game ends, the last action of every policy seat is marked done.

        rec = TransitionRecorder(num_envs)
        rec.add(obs, mask, seat, pid, actions, extras={"logp": lp, "value": v})
        ... = env.step(actions)
        rec.reward(rewards, dones)
        ...
        batch = rec.take_finished()       # finished episodes; the rest stay for the next batch

    Keep one recorder for the whole run. A new one per batch would forget the
    actions of games still in progress, so they would never get their reward.
    """

    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.rows = []                          # dicts
        self._last = np.full((num_envs, 4), -1, dtype=np.int64)
        self._episode = np.zeros(num_envs, dtype=np.int64)

    def add(self, obs, mask, seat, pid, actions, extras=None):
        for i in range(self.num_envs):
            row = {"env": i, "episode": int(self._episode[i]), "seat": int(seat[i]), "pid": int(pid[i]),
                   "obs": obs[i], "mask": mask[i], "action": int(actions[i]), "reward": 0.0, "done": False}
            if extras:
                for k, v in extras.items():
                    row[k] = v[i]
            self._last[i, seat[i]] = len(self.rows)
            self.rows.append(row)

    def reward(self, rewards, dones):
        for i in range(self.num_envs):
            for s in range(4):
                j = self._last[i, s]
                if rewards[i, s] and j >= 0:
                    self.rows[j]["reward"] += float(rewards[i, s])
            if dones[i]:
                for s in range(4):
                    j = self._last[i, s]
                    if j >= 0:
                        self.rows[j]["done"] = True
                self._last[i] = -1
                self._episode[i] += 1

    def trajectories(self, pid=None):
        groups = {}
        for row in self.rows:
            if pid is not None and row["pid"] != pid:
                continue
            groups.setdefault((row["env"], row["episode"], row["seat"]), []).append(row)
        return list(groups.values())

    def take_finished(self):
        """Remove and return the trajectories of all finished episodes.

        Episodes still in progress stay in the recorder, so every action comes
        out exactly once, with its final reward. Filter by row["pid"] if only
        some policies are learning.
        """
        done, kept = {}, []
        for row in self.rows:
            if row["episode"] < self._episode[row["env"]]:
                done.setdefault((row["env"], row["episode"], row["seat"]), []).append(row)
            else:
                self._last[row["env"], row["seat"]] = len(kept)
                kept.append(row)
        self.rows = kept
        return list(done.values())
