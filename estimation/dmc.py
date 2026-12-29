"""Deep Monte Carlo self-play with two networks: one bids, one plays cards.

    uv run --group train python -m estimation.dmc --name first --minutes 10

Each network guesses, for every legal move, how the hand will end for the seat
to act: its hand score minus the average of the other three. The seat makes the
move with the highest guess, or now and then a random one. When the hand ends,
every move in it is trained towards the result the hand really had. This is the
method of DouZero (Zha et al., 2021). As there, the playing network takes the
card as an input, so what it learns about one card carries over to the others.
The bidding network gives one value for each action. docs/TRAINING.md has the
plan.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np
import torch
from torch import nn

from . import actions as A
from .arena import compare_hands
from .bots import HeuristicBot
from .observation import OBS_VERSION, OFFSETS, SECTIONS
from .selfplay import SelfPlayVecEnv, TransitionRecorder

# The reward is one hand's points before doubling, so neither network gets the
# game score, the hand number or the multiplier: they can't change the best move.
_UNUSED = {"totals", "hand_index", "multiplier"}
_PLAY_ONLY = {"played_by", "trick", "led", "tricks", "need", "need_is", "voids", "trick_of", "leaders"}
PLAY_ORDER = {"trick_of", "leaders"}
PLAY_SECTIONS = [n for n, _ in SECTIONS if n not in _UNUSED]
BID_SECTIONS = [n for n in PLAY_SECTIONS if n not in _PLAY_ONLY]


class ValueNet(nn.Module):
    """Guesses the result of the hand for each action in [low, high)."""

    def __init__(self, sections, low, high, hidden=512, layers=3):
        super().__init__()
        self.config = {"sections": list(sections), "low": low, "high": high, "hidden": hidden, "layers": layers}
        self.low, self.high = low, high
        columns = [i for name in sections for i in range(*OFFSETS[name])]
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        sizes = [len(columns)] + [hidden] * layers
        parts = []
        for a, b in zip(sizes, sizes[1:]):
            parts += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*parts, nn.Linear(hidden, high - low))

    def forward(self, obs):
        return self.body(obs[:, self.columns])


    def values(self, obs, legal):
        """Value of every action, [N, high - low]. `legal` says which ones matter."""
        return self(obs)

    def value_of(self, obs, action):
        """Value of one action per row (numbered from `low`)."""
        return self(obs).gather(1, action[:, None])[:, 0]


class CardNet(nn.Module):
    """Guesses the result of the hand for playing one card: (what I see, facts about the card) -> value."""

    N_FACTS = 12 + 13

    def __init__(self, sections, hidden=512):
        super().__init__()
        self.config = {"sections": list(sections), "hidden": hidden}
        self.low, self.high = A.PLAY_OFFSET, A.N_ACTIONS
        columns = [i for name in sections for i in range(*OFFSETS[name])]
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.register_buffer("rank", torch.eye(13).repeat(4, 1), persistent=False)
        self.register_buffer("above", torch.tril(torch.ones(13, 13), -1), persistent=False)
        self.state_net = nn.Sequential(nn.Linear(len(columns), hidden), nn.ReLU(), nn.Linear(hidden, 128), nn.ReLU())
        self.card_net = nn.Sequential(nn.Linear(128 + self.N_FACTS, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                      nn.Linear(128, 1))

    def facts(self, obs):
        """What the viewer can work out about each card, [N, 52, N_FACTS]. Nothing hidden is used."""
        n = len(obs)
        part = {k: obs[:, slice(*OFFSETS[k])] for k in ("hand", "played_by", "trick", "trump", "led", "voids")}
        hand = part["hand"].view(n, 4, 13)
        out = 1 - hand - part["played_by"].view(n, 4, 4, 13).sum(1)          # cards still in other hands
        higher, lower = out @ self.above, out @ self.above.T
        trick = part["trick"].view(n, 4, 4, 13).sum(1)
        trump, led = part["trump"][:, :4, None], part["led"][:, :4, None]
        power = torch.arange(1, 14, device=obs.device) + 20 * led + 100 * trump
        best = (trick * power).amax((1, 2), keepdim=True)
        beats = ((power > best) & (((led + trump) > 0) | (best == 0))).float()   # takes the trick as it stands
        on_table = trick.sum((1, 2))[:, None, None]
        shown_out = part["voids"].view(n, 4, 4)[:, 1:].sum(1)[:, :, None]        # others known to be out of the suit
        columns = [beats, higher / 4, (higher == 0).float(), lower / 4, out.sum(2, keepdim=True) / 4, trump, led,
                   hand.sum(2, keepdim=True) / 4, shown_out / 3, (on_table == 3).float(), on_table / 3,
                   (out * trump).sum((1, 2), keepdim=True) / 4]
        facts = torch.stack([c.expand(n, 4, 13).reshape(n, 52) for c in columns], 2)
        return torch.cat([facts, self.rank.expand(n, 52, 13)], 2)

    def _pairs(self, obs, row, card):
        state = self.state_net(obs[:, self.columns])
        return self.card_net(torch.cat([state[row], self.facts(obs)[row, card]], 1))[:, 0]

    def values(self, obs, legal):
        row, card = legal.nonzero(as_tuple=True)
        values = torch.full(legal.shape, -torch.inf, device=obs.device)
        values[row, card] = self._pairs(obs, row, card)
        return values

    def value_of(self, obs, action):
        return self._pairs(obs, torch.arange(len(obs), device=obs.device), action)


class DMCAgent:
    """The two networks behind one interface: act(obs, mask) for a batch of seats."""

    def __init__(self, hidden=512, layers=3, play_order=True, device="cpu"):
        play = [n for n in PLAY_SECTIONS if play_order or n not in PLAY_ORDER]
        self.device = device
        self.nets = {"bid": ValueNet(BID_SECTIONS, 0, A.PLAY_OFFSET, hidden, layers).to(device),
                     "play": CardNet(play, hidden).to(device)}

    @torch.no_grad()
    def act(self, obs, mask, eps=None, rng=None):
        """Best legal action per row. `eps` = {"bid": p, "play": p} mixes in random legal moves."""
        actions = np.zeros(len(obs), dtype=np.int64)
        playing = mask[:, A.PLAY_OFFSET:].any(axis=1)
        for name, rows in (("bid", np.flatnonzero(~playing)), ("play", np.flatnonzero(playing))):
            if not len(rows):
                continue
            net = self.nets[name]
            legal = mask[rows, net.low:net.high]
            values = net.values(torch.from_numpy(obs[rows]).to(self.device), torch.from_numpy(legal).to(self.device)).cpu().numpy()
            values[~legal] = -np.inf
            best = values.argmax(axis=1)
            if eps:
                explore = rng.random(len(rows)) < eps[name]
                random_move = (rng.random(legal.shape) * legal).argmax(axis=1)
                best = np.where(explore, random_move, best)
            actions[rows] = net.low + best
        return actions

    def state(self):
        return {"obs_version": OBS_VERSION,
                "nets": {k: {"config": n.config, "weights": n.state_dict()} for k, n in self.nets.items()}}

    @classmethod
    def from_state(cls, state, device="cpu"):
        if state["obs_version"] != OBS_VERSION:
            raise ValueError(f"model was trained on observation version {state['obs_version']}, this is {OBS_VERSION}")
        agent = cls.__new__(cls)
        agent.device, agent.nets = device, {}
        for name, saved in state["nets"].items():
            net = (CardNet if name == "play" else ValueNet)(**saved["config"]).to(device)
            net.load_state_dict(saved["weights"])
            agent.nets[name] = net
        return agent

    @classmethod
    def load(cls, path, device="cpu"):
        return cls.from_state(torch.load(path, map_location=device, weights_only=True), device)


class Trainer:
    """Plays hands against itself and trains both networks on how they ended."""

    def __init__(self, agent, num_envs=512, lr=1e-3, eps_bid=0.05, eps_play=0.01, must_open=0.5, reward_scale=1 / 20,
                 seed=0):
        self.agent = agent
        self.must_open = must_open
        self.eps = {"bid": eps_bid, "play": eps_play}
        self.reward_scale = reward_scale
        self.rng = np.random.default_rng(seed)
        # One hand per episode, so the end of an episode is the end of a hand and
        # nothing is ever doubled. The hand number is random, to include speed hands.
        self.env = SelfPlayVecEnv(num_envs, n_hands=1, start_hand="random", reward_scale=reward_scale, seed=seed)
        self.recorder = TransitionRecorder(num_envs)
        self.optimizers = {k: torch.optim.Adam(n.parameters(), lr=lr) for k, n in agent.nets.items()}
        self.now = self.env.reset()
        self.hands = 0      # hands finished so far
        self.stats = {}     # share of hands passed out, and of calls made, in the last collect()

    def _keep_auctions_open(self, obs, mask):
        """Now and then, stop the last seat from passing a hand out.

        Early on the networks play badly, so bidding loses points and passing
        costs nothing. Left alone they learn to pass every hand, and then never
        see an auction hand again to learn from. Making the last seat bid, in
        `must_open` of those cases, keeps such hands coming. It still picks the
        bid it thinks is best, and this only happens in training.
        """
        kind = obs[:, slice(*OFFSETS["bid_kind"])].reshape(-1, 4, 4)
        others_out = (kind[:, 1:, 1:3].max(axis=2) > 0).all(axis=1)     # passed or made a Dash Call
        no_bid = kind[:, :, 3].max(axis=1) == 0
        bidding = obs[:, OFFSETS["phase"][0] + 1] > 0
        rows = np.flatnonzero(bidding & others_out & no_bid)
        rows = rows[self.rng.random(len(rows)) < self.must_open]
        if len(rows):
            mask = mask.copy()
            mask[rows, A.PASS] = False
        return mask

    def collect(self, hands):
        """Play until `hands` more hands have ended. Returns {"bid"/"play": (obs, action, result)}."""
        goal, ended = self.env.hands_played + hands, []
        while self.env.hands_played < goal:
            obs, mask, seat, pid = self.now
            actions = self.agent.act(obs, self._keep_auctions_open(obs, mask), self.eps, self.rng)
            self.recorder.add(obs, mask, seat, pid, actions)
            *self.now, rewards, dones, infos = self.env.step(actions)
            ended += [i["hand_log"][0] for i in infos if i]
            self.recorder.reward(rewards, dones)
        self.hands += len(ended)
        played = [h for h in ended if not h["passed"]]
        self.stats = {"passed_out": 1 - len(played) / len(ended),
                      "calls_made": float(np.mean([h["made"] for h in played])) if played else 0.0}
        data = {"bid": ([], [], []), "play": ([], [], [])}
        for moves in self.recorder.take_finished():
            result = sum(m["reward"] for m in moves)       # the same target for every move of the hand
            for m in moves:
                if m["mask"].sum() > 1:                      # a forced move teaches nothing
                    obs, act, res = data["play" if m["action"] >= A.PLAY_OFFSET else "bid"]
                    obs.append(m["obs"])
                    act.append(m["action"])
                    res.append(result)
        return {k: (np.stack(o), np.array(a), np.array(r, dtype=np.float32)) for k, (o, a, r) in data.items()}

    def learn(self, data, batch_size=1024):
        """One pass over the data. Returns each network's typical error, in points."""
        errors = {}
        for name, (obs, act, res) in data.items():
            net, opt = self.agent.nets[name], self.optimizers[name]
            order, total = self.rng.permutation(len(act)), 0.0
            for i in range(0, len(order), batch_size):
                rows = order[i:i + batch_size]
                seen = torch.from_numpy(obs[rows]).to(self.agent.device)
                chosen = torch.from_numpy(act[rows] - net.low).to(self.agent.device)
                target = torch.from_numpy(res[rows]).to(self.agent.device)
                loss = nn.functional.mse_loss(net.value_of(seen, chosen), target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(rows)
            errors[name] = math.sqrt(total / len(order)) / self.reward_scale
        return errors

    def state(self):
        return {**self.agent.state(), "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()}}


def _worker(pipe, state, kwargs):
    torch.set_num_threads(1)
    trainer = Trainer(DMCAgent.from_state(state), **kwargs)
    while (job := pipe.recv()) is not None:
        weights, hands = job
        for name, net in trainer.agent.nets.items():
            net.load_state_dict(weights[name])
        before = trainer.hands
        data = trainer.collect(hands)
        pipe.send((data, trainer.stats, trainer.hands - before))
    pipe.close()


class ParallelTrainer(Trainer):
    """Same training, with the hands played by `workers` other processes."""

    def __init__(self, agent, workers, num_envs=512, seed=0, **kwargs):
        super().__init__(agent, num_envs=1, seed=seed, **kwargs)
        kwargs["num_envs"] = max(1, num_envs // workers)
        state = {**agent.state(), "nets": {k: {"config": n.config, "weights": self._weights(n)}
                                           for k, n in agent.nets.items()}}
        ctx = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        for i in range(workers):
            mine, theirs = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(theirs, state, {**kwargs, "seed": seed + 1_000_003 * (i + 1)}), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(mine)
            self.processes.append(p)

    @staticmethod
    def _weights(net):
        return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    def collect(self, hands):
        weights = {k: self._weights(n) for k, n in self.agent.nets.items()}
        for pipe in self.pipes:
            pipe.send((weights, math.ceil(hands / len(self.pipes))))
        parts = [pipe.recv() for pipe in self.pipes]
        played = [n for _, _, n in parts]
        self.hands += sum(played)
        self.stats = {k: float(np.average([s[k] for _, s, _ in parts], weights=played)) for k in parts[0][1]}
        return {k: tuple(np.concatenate(c) for c in zip(*(d[k] for d, _, _ in parts))) for k in parts[0][0]}

    def close(self):
        for pipe in self.pipes:
            pipe.send(None)
        for p in self.processes:
            p.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="results go to runs/<name>/")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/latest.pt")
    ap.add_argument("--no-play-order", action="store_true", help="hide the order of play, to measure what it adds")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="processes that play hands")
    ap.add_argument("--hands", type=int, default=2000, help="hands played between training passes")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps-bid", type=float, default=0.05)
    ap.add_argument("--eps-play", type=float, default=0.01)
    ap.add_argument("--must-open", type=float, default=0.5,
                    help="how often the last seat may not pass a hand out, in training only")
    ap.add_argument("--eval-every", type=float, default=5, help="minutes between checks against HeuristicBot")
    ap.add_argument("--eval-deals", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    folder = pathlib.Path("runs") / args.name
    latest = folder / "latest.pt"
    if latest.exists() and not args.resume:
        ap.error(f"{latest} exists: pass --resume or pick another --name")
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    hands = 0
    saved = torch.load(latest, map_location=args.device, weights_only=True) if args.resume else None
    agent = DMCAgent.from_state(saved, args.device) if saved else \
        DMCAgent(args.hidden, play_order=not args.no_play_order, device=args.device)
    if saved:
        hands = saved["hands"]
    # a resumed run gets new deals, not the ones it started with
    trainer = ParallelTrainer(agent, args.workers, args.envs, seed=args.seed + hands, lr=args.lr,
                              eps_bid=args.eps_bid, eps_play=args.eps_play, must_open=args.must_open)
    if saved:
        for k, o in trainer.optimizers.items():
            o.load_state_dict(saved["optimizers"][k])

    def check(errors):
        mean, margin = compare_hands(agent.act, HeuristicBot(), args.eval_deals)
        row = {"hands": hands, "minutes": round((time.time() - start) / 60, 1), "vs_heuristic": round(mean, 2),
               "margin": round(margin, 2), **{f"error_{k}": v for k, v in errors.items()},
               **{k: round(v, 3) for k, v in trainer.stats.items()}}
        with open(folder / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        torch.save({**trainer.state(), "hands": hands}, latest)
        torch.save({**agent.state(), "hands": hands}, folder / f"hands-{hands:08d}.pt")     # to compare stages later
        print(f"{hands:>9,} hands  {row['minutes']:>6} min  vs 3 HeuristicBots {mean:+.2f} ± {margin:.2f} points per hand"
              f"  errors {errors}  {({k: f'{v:.0%}' for k, v in trainer.stats.items()})}", flush=True)

    start = last = time.time()
    errors = {}
    check(errors)
    while time.time() - start < args.minutes * 60:
        before = trainer.hands
        errors = {k: round(v, 1) for k, v in trainer.learn(trainer.collect(args.hands)).items()}
        hands += trainer.hands - before
        if time.time() - last > args.eval_every * 60:
            check(errors)
            last = time.time()
    if time.time() - last > 1:
        check(errors)
    trainer.close()


if __name__ == "__main__":
    main()
