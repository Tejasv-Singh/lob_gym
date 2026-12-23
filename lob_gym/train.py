"""Train the SAC agents, one per cost scenario and seed.

The agent that gets reported is always the last one, not the best checkpoint. Validation
scores are logged for the learning curves and never used to pick a model.
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from lob_gym.evaluate import evaluate, summarise
from lob_gym.experiment import RESULTS_DIR, Experiment
from lob_gym.policies import Actor, load_actors, save_actors

WARM_UP = 1_000  # steps of random actions before learning starts


def train_agent(name: str, stages: tuple[str, ...], seed: int) -> tuple[Actor, pd.DataFrame]:
    """Train one agent through one or more cost scenarios, in order.

    Every stage gets the full number of timesteps. Returns the final actor and the
    validation curve, scored under the costs of the stage the agent was in.
    """
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)  # the networks are tiny, so more threads only add overhead
    experiment = Experiment.load(name)
    settings = experiment.training
    curve: list[dict] = []

    class LogValidation(BaseCallback):
        def __init__(self, scenario: str) -> None:
            super().__init__()
            self.scenario = scenario
            self.env = experiment.env(scenario, "val")

        def _on_step(self) -> bool:
            if self.num_timesteps % settings["eval_every"] == 0:
                score = summarise(evaluate(self.env, Actor.from_sb3(self.model)))
                where = {"scenario": self.scenario, "seed": seed, "step": self.num_timesteps}
                curve.append({**where, **score})
            return True

    model = SAC(
        "MlpPolicy",
        experiment.env(stages[0], "train", training=True),
        policy_kwargs={"net_arch": [64, 64]},
        learning_rate=3e-4,
        batch_size=256,
        buffer_size=settings["timesteps"],
        learning_starts=WARM_UP,
        train_freq=4,
        gradient_steps=2,
        gamma=0.99,
        seed=seed,
        device="cpu",
    )
    for i, scenario in enumerate(stages):
        if i > 0:
            # Same networks, new costs. Old transitions carry the old rewards, so drop them
            # and refill the buffer with random actions, as at the start of training.
            model.set_env(experiment.env(scenario, "train", training=True))
            model.replay_buffer.reset()
            model.learning_starts = model.num_timesteps + WARM_UP
        model.learn(settings["timesteps"], LogValidation(scenario), reset_num_timesteps=i == 0)
    return Actor.from_sb3(model), pd.DataFrame(curve)


def train_all(name: str, workers: int = 1, only: str | None = None) -> None:
    """Train a config and save the actors and curves under ``results/``.

    ``only`` limits the run to one scenario, or to ``switch``. Everything else in the
    results folder is left as it is.
    """
    experiment = Experiment.load(name)
    out = RESULTS_DIR / experiment.name
    out.mkdir(parents=True, exist_ok=True)
    plan = {scenario: (scenario,) for scenario in experiment.scenarios}
    plan["switch"] = tuple(experiment.training["switch"])
    if only is not None:
        plan = {only: plan[only]}

    saved = out / "actors.npz"
    actors = load_actors(saved) if saved.exists() else {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {
            (label, seed): pool.submit(train_agent, name, stages, seed)
            for label, stages in plan.items()
            for seed in range(experiment.training["seeds"])
        }
        curves: dict[str, list[pd.DataFrame]] = {}
        for (label, seed), future in futures.items():
            actors[f"{label}/{seed}"], curve = future.result()
            curves.setdefault(label, []).append(curve)
            last = curve.iloc[-1]
            print(
                f"{experiment.name} {label:<12} seed {seed}  "
                f"validation net {last['net']:+8.2f} bps, {last['trades']:.1f} trades per episode",
                flush=True,
            )
    save_actors(saved, actors)
    for label, parts in curves.items():
        pd.concat(parts).round(4).to_csv(out / f"curve_{label}.csv", index=False)
