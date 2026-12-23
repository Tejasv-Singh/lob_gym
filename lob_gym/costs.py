"""What it costs to trade, on top of crossing the spread."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeeSchedule:
    """Fees charged per side as a share of traded value, in basis points."""

    name: str
    components_bps: Mapping[str, float] = field(default_factory=dict)

    @property
    def bps(self) -> float:
        return sum(self.components_bps.values())

    def charge(self, notional: float) -> float:
        return abs(notional) * self.bps / 1e4


NO_FEES = FeeSchedule("none")

# Statutory and exchange charges for a Hong Kong stock on 1 September 2025, per side.
# Broker commission is left out, and stamp duty is not rounded up to the next dollar,
# so the real bill is slightly higher than this.
HKEX_2025 = FeeSchedule(
    "hkex_2025",
    {
        "stamp_duty": 10.0,
        "trading_fee": 0.565,
        "settlement_fee": 0.42,
        "sfc_levy": 0.27,
        "afrc_levy": 0.015,
    },
)

SCHEDULES = {s.name: s for s in (NO_FEES, HKEX_2025)}
