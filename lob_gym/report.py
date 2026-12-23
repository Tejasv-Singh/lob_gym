"""Score every policy on the test split and write the tables and figures.

Needs only the committed actors, so it runs without PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lob_gym import economics
from lob_gym.env import LOBEnv
from lob_gym.evaluate import episode_result, evaluate, summarise
from lob_gym.experiment import RESULTS_DIR, SCENARIO_NAMES, Experiment
from lob_gym.policies import Actor, ImbalanceRule, do_nothing, load_actors

EDGE_HORIZONS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def score_test(experiment: Experiment) -> dict[str, dict]:
    """Test results for each scenario: nothing, rule, trained agents, perfect foresight."""
    actors = load_actors(RESULTS_DIR / experiment.name / "actors.npz")
    results: dict[str, dict] = {}
    for scenario in experiment.scenarios:
        env = experiment.env(scenario, "test")
        results[scenario] = {
            "Do nothing": summarise(evaluate(env, do_nothing)),
            "Imbalance rule": summarise(evaluate(env, ImbalanceRule())),
            "SAC agent": _score_seeds(env, actors, scenario),
            "Perfect foresight": summarise(_foresight(env)),
        }
    return results


def score_switch(experiment: Experiment) -> dict[str, dict]:
    """Agents trained for free, sent into a market with costs: at once, and after retraining."""
    actors = load_actors(RESULTS_DIR / experiment.name / "actors.npz")
    before, after = experiment.training["switch"]
    env = experiment.env(after, "test")
    return {
        "Trained for free": _score_seeds(env, actors, before),
        "Trained for free, then with costs": _score_seeds(env, actors, "switch"),
    }


def _score_seeds(env: LOBEnv, actors: dict[str, Actor], label: str) -> dict:
    runs = [evaluate(env, a) for name, a in actors.items() if name.startswith(f"{label}/")]
    # All seeds trade the same episodes. Averaging them per episode first keeps the
    # standard error about the market sample, instead of counting it once per seed.
    result = summarise(pd.concat(runs).groupby("start", as_index=False).mean())
    result["net_by_seed"] = [float(run["net"].mean()) for run in runs]
    result["trades_by_seed"] = [float(run["trades"].mean()) for run in runs]
    return result


def _foresight(env: LOBEnv) -> pd.DataFrame:
    rows = []
    for start in env.episode_starts():
        plan = economics.perfect_foresight(env, start)
        env.reset(options={"start": start})
        for action in plan:
            env.step(np.array([action]))
        rows.append(episode_result(env, start))
    return pd.DataFrame(rows)


def score_economics(experiment: Experiment) -> dict:
    book, splits = experiment.data.book, experiment.data.splits
    fees = experiment.env_config(experiment.scenarios[-1]).fees
    return {
        "spread_bps": economics.round_trip_cost(book),
        "fees_bps": 2 * fees.bps,
        "round_trip_bps": economics.round_trip_cost(book, fees),
        "moves": economics.cost_vs_move(book, fees),
        "signals": [
            economics.signal_edge(book, experiment.features, splits, h) for h in EDGE_HORIZONS
        ],
    }


def write_report(names: list[str]) -> dict:
    """Recompute ``results/results.json`` and the figures. Returns the results."""
    from lob_gym import plots

    path = RESULTS_DIR / "results.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        experiment = Experiment.load(name)
        report[name] = {
            "data": experiment.data.book.name,
            "economics": score_economics(experiment),
            "test": score_test(experiment),
            "switch": score_switch(experiment),
        }
        print(f"\n{experiment.data.book.name}, test split\n")
        print(markdown_table({**report[name]["test"], "Costs switched on": report[name]["switch"]}))
    path.write_text(json.dumps(_rounded(report), indent=1) + "\n")
    plots.draw_all(report, RESULTS_DIR)
    return report


def markdown_table(test: dict[str, dict]) -> str:
    lines = [
        "| Cost of trading | Policy | Net | Price moves | Spread | Fees | Trades |",
        "|---|---|--:|--:|--:|--:|--:|",
    ]
    for scenario, policies in test.items():
        for i, (policy, r) in enumerate(policies.items()):
            label = SCENARIO_NAMES.get(scenario, scenario) if i == 0 else ""
            error = f" ± {r['net_se']:.1f}" if r["trades"] else ""
            cells = [f"{r['net']:+.1f}{error}", f"{r['gross']:+.1f}"]
            cells += [f"{-r[k]:.1f}" if r[k] > 0.05 else "0" for k in ("spread", "fees")]
            lines.append(f"| {label} | {policy} | {' | '.join(cells)} | {r['trades']:.1f} |")
    return "\n".join(lines).replace("+0.0 ", "0 ").replace("-0.0 ", "0 ")


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def load_results(path: str | Path = RESULTS_DIR / "results.json") -> dict:
    return json.loads(Path(path).read_text())
