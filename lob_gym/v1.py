"""Re-score the first version of this project (June 2026).

v1 paid the agent once per trade: the mid-price 50 rows later, minus the fill price,
minus a size penalty. While it waited, it was charged a small fee per unit held. The
weights of both saved agents are in ``data/``, and this module replays them with v1's
exact rules, then splits the score into its parts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lob_gym.datasets import PULSE_FILE, ROOT

LEVELS, TRADE_SIZE, LOOKAHEAD = 5, 100, 50
IMPACT_PENALTY = HOLD_PENALTY = 1e-4


def load(path: str | Path = PULSE_FILE) -> pd.DataFrame:
    return pd.read_parquet(path)


def observations(df: pd.DataFrame) -> np.ndarray:
    """v1's 24 inputs: raw book levels, three signals and one unused slot."""
    mid = df["mid_price"]
    cols = []
    for i in range(1, LEVELS + 1):
        cols += [
            (df[f"bid_price_{i}"] - mid) / mid,
            df[f"bid_size_{i}"],
            (df[f"ask_price_{i}"] - mid) / mid,
            df[f"ask_size_{i}"],
        ]
    cols += [df["obi"], df["ofi"], df["weighted_obi"], pd.Series(0.0, index=df.index)]
    return np.column_stack(cols).astype(np.float32)


def rule_actions(df: pd.DataFrame, threshold: float = 0.2) -> np.ndarray:
    """v1's baseline: full size in the direction of the book imbalance, on every row."""
    obi = df["obi"].to_numpy(dtype=np.float32)
    active = np.abs(obi) > threshold
    return np.column_stack([np.where(active, np.sign(obi), 0.0), active.astype(float)])


def agent_actions(df: pd.DataFrame, checkpoint: str) -> np.ndarray:
    from stable_baselines3 import SAC

    model = SAC.load(ROOT / "data" / checkpoint, device="cpu")
    return model.predict(observations(df), deterministic=True)[0]


def score(df: pd.DataFrame, actions: np.ndarray) -> dict[str, float]:
    """Total v1 reward for one pass over the data, and the four parts it is made of."""
    n = len(df) - LOOKAHEAD - 1
    mid = df["mid_price"].to_numpy()
    later = mid[LOOKAHEAD : LOOKAHEAD + n]
    mid = mid[:n]

    direction = np.clip(actions[:n, 0].astype(float), -1, 1)
    qty = (np.clip(actions[:n, 1].astype(float), 0, 1) * TRADE_SIZE).astype(int)
    trading = (qty > 0) & (np.abs(direction) > 0.1)
    sign = np.where(trading, np.where(direction > 0, 1, -1), 0)

    ask_cost, ask_filled = _walk(df, "ask", qty)
    bid_cost, bid_filled = _walk(df, "bid", qty)
    filled = np.where(sign > 0, ask_filled, np.where(sign < 0, bid_filled, 0.0))
    paid = np.where(sign > 0, ask_cost, np.where(sign < 0, bid_cost, 0.0))
    position = np.cumsum(sign * filled)

    parts = {
        "price_moves": float((sign * (later - mid) * filled).sum()),
        "spread": -float((sign * (paid - mid * filled)).sum()),
        "size_penalty": -float((IMPACT_PENALTY * filled**2).sum()),
        "holding_penalty": -float((HOLD_PENALTY * np.abs(position))[~trading].sum()),
    }
    return {
        "reward": sum(parts.values()),
        **parts,
        "trades": int(trading.sum()),
        "units": float(filled.sum()),
        "largest_position": float(np.abs(position).max()),
    }


def _walk(df: pd.DataFrame, side: str, qty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised book walk: notional and filled size for every row at once."""
    left = qty.astype(float)
    notional, filled = np.zeros(len(qty)), np.zeros(len(qty))
    for i in range(1, LEVELS + 1):
        take = np.minimum(left, np.floor(df[f"{side}_size_{i}"].to_numpy()[: len(qty)]))
        notional += take * df[f"{side}_price_{i}"].to_numpy()[: len(qty)]
        filled += take
        left -= take
    return notional, filled


def rescore() -> pd.DataFrame:
    """The v1 results table."""
    df = load()
    policies = {
        "Do nothing": np.zeros((len(df), 2)),
        "Agent, 5,000 steps": agent_actions(df, "best_model.zip"),
        "Imbalance rule": rule_actions(df),
        "Agent, 100,000 steps": agent_actions(df, "sac_lob_agent.zip"),
    }
    return pd.DataFrame({name: score(df, a) for name, a in policies.items()}).T
