"""Run a policy over back-to-back episodes and report where its money went."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lob_gym.env import LOBEnv
from lob_gym.policies import Policy


def evaluate(env: LOBEnv, policy: Policy) -> pd.DataFrame:
    """One row per episode. Money is in basis points of the maximum position's value."""
    rows = []
    for start in env.episode_starts():
        obs, _ = env.reset(options={"start": start})
        done = False
        while not done:
            obs, _, done, _, _ = env.step(policy(obs))
        rows.append(episode_result(env, start))
    return pd.DataFrame(rows)


def episode_result(env: LOBEnv, start: int) -> dict[str, float]:
    ledger, scale = env.ledger, 1e4 / (env.config.max_position * env.book.mid[start])
    return {
        "start": start,
        "net": ledger.net * scale,
        "gross": ledger.gross * scale,
        "spread": ledger.spread * scale,
        "fees": ledger.fees * scale,
        "trades": ledger.trades,
    }


def summarise(episodes: pd.DataFrame) -> dict[str, float]:
    """Means per episode, with the standard error of the net result."""
    n = len(episodes)
    out = {k: float(episodes[k].mean()) for k in ("net", "gross", "spread", "fees", "trades")}
    out["net_se"] = float(episodes["net"].std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    out["episodes"] = n
    return out
