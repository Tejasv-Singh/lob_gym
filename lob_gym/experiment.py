"""Read an experiment config and build the environments it describes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml

from lob_gym import datasets
from lob_gym.costs import NO_FEES, SCHEDULES
from lob_gym.env import EnvConfig, LOBEnv
from lob_gym.features import compute_features

CONFIG_DIR = datasets.ROOT / "configs"
RESULTS_DIR = datasets.ROOT / "results"
SCENARIO_NAMES = {"free": "Free trading", "spread": "Spread", "spread_fees": "Spread + fees"}


@dataclass(frozen=True)
class Experiment:
    name: str
    raw: dict

    @classmethod
    def load(cls, name: str) -> Experiment:
        """``name`` is a file in ``configs/`` without its extension, or a path."""
        path = Path(name) if name.endswith((".yaml", ".yml")) else CONFIG_DIR / f"{name}.yaml"
        with open(path) as f:
            return cls(path.stem, yaml.safe_load(f))

    @cached_property
    def data(self) -> datasets.Dataset:
        return datasets.load(self.raw["dataset"])

    @cached_property
    def features(self) -> np.ndarray:
        return compute_features(self.data.book)

    @property
    def scenarios(self) -> list[str]:
        return list(self.raw["scenarios"])

    @property
    def training(self) -> dict:
        return self.raw["training"]

    def env_config(self, scenario: str) -> EnvConfig:
        options = {**self.raw["env"], **self.raw["scenarios"][scenario]}
        fees = SCHEDULES[options.pop("fees", NO_FEES.name)]
        return EnvConfig(**options, fees=fees)

    def env(self, scenario: str, split: str, training: bool = False) -> LOBEnv:
        config = self.env_config(scenario)
        if training:
            # One day has one trend. Mirroring half of the episodes stops the agent from
            # learning "always be long" from it.
            config = replace(config, mirror=True, reward_scale=0.1)
        return LOBEnv(self.data.book, config, self.data.splits[split], self.features)
