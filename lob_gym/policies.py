"""Hand-written policies to compare the agent with, and a loader for trained agents."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from lob_gym import features


class Policy(Protocol):
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Map an observation to a target position in [-1, 1]."""


def do_nothing(obs: np.ndarray) -> np.ndarray:
    return np.zeros(1, dtype=np.float32)


def buy_and_hold(obs: np.ndarray) -> np.ndarray:
    return np.ones(1, dtype=np.float32)


class ImbalanceRule:
    """The one-line rule: long when bids outweigh asks, short when asks outweigh bids."""

    def __init__(self, threshold: float = 0.2) -> None:
        self.threshold = threshold
        self._column = features.NAMES.index("obi")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obi = obs[self._column]
        side = float(obi > self.threshold) - float(obi < -self.threshold)
        return np.array([side], dtype=np.float32)


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self._rng.uniform(-1, 1, size=1).astype(np.float32)


class Actor:
    """The deterministic half of a trained SAC policy, in plain numpy.

    Stable-Baselines3 checkpoints also carry critics, targets and optimiser state. Only
    the actor is needed to trade, so that is all that gets committed, and results can be
    checked without installing PyTorch.
    """

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.layers = layers

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        for weight, bias in self.layers[:-1]:
            x = np.maximum(weight @ x + bias, 0.0)
        weight, bias = self.layers[-1]
        return np.tanh(weight @ x + bias)

    @classmethod
    def from_sb3(cls, model) -> Actor:
        import torch

        actor = model.policy.actor
        linear = [m for m in actor.latent_pi if isinstance(m, torch.nn.Linear)] + [actor.mu]
        return cls([tuple(p.detach().numpy().copy() for p in (m.weight, m.bias)) for m in linear])


def save_actors(path: str | Path, actors: dict[str, Actor]) -> None:
    arrays = {
        f"{name}/{i}/{kind}": array
        for name, actor in actors.items()
        for i, layer in enumerate(actor.layers)
        for kind, array in zip(("weight", "bias"), layer, strict=True)
    }
    np.savez_compressed(path, **arrays)


def load_actors(path: str | Path) -> dict[str, Actor]:
    with np.load(path) as f:
        names = sorted({key.rsplit("/", 2)[0] for key in f.files})
        depth = {n: sum(k.startswith(f"{n}/") for k in f.files) // 2 for n in names}
        return {
            n: Actor([(f[f"{n}/{i}/weight"], f[f"{n}/{i}/bias"]) for i in range(depth[n])])
            for n in names
        }
