"""Every unit of money has to be accounted for."""

import numpy as np
import pytest
from conftest import make_book

from lob_gym import HKEX_2025, NO_FEES, EnvConfig, FeeSchedule, LOBEnv

TEN_BPS = FeeSchedule("ten", {"all": 10.0})


def play(env, actions, start=0):
    env.reset(options={"start": start})
    return sum(env.step([a])[1] for a in actions)


def test_round_trip_worked_by_hand():
    # Buy 10 at 100.01, the mid rises from 100 to 101, sell 10 at 100.99.
    book = make_book([100, 100, 100, 101, 101, 101])
    env = LOBEnv(book, EnvConfig(max_position=10, decision_every=2, episode_steps=2, fees=TEN_BPS))
    reward = play(env, [1, 1])
    fees = (1000.1 + 1009.9) * 0.001
    assert env.ledger.gross == pytest.approx(10 * 1.0)
    assert env.ledger.spread == pytest.approx(10 * 0.01 * 2)
    assert env.ledger.fees == pytest.approx(fees)
    assert env.cash == pytest.approx(1009.9 - 1000.1 - fees)
    assert reward == pytest.approx(env.cash / (10 * 100) * 1e4)


def test_round_trip_in_a_frozen_market_costs_the_spread_and_two_fees():
    book = make_book([500] * 20, half_spread=0.25, tick=0.5)
    env = LOBEnv(book, EnvConfig(max_position=20, episode_steps=1, fees=HKEX_2025))
    reward = play(env, [1])
    spread_bps = 0.5 / 500 * 1e4
    assert reward == pytest.approx(-(spread_bps + 2 * HKEX_2025.bps), rel=1e-6)


def test_hong_kong_fees_add_up():
    # 10 stamp duty + 0.565 trading fee + 0.42 settlement + 0.27 SFC + 0.015 AFRC.
    assert HKEX_2025.bps == pytest.approx(11.27)
    assert HKEX_2025.charge(1_000_000) == pytest.approx(1_127.0)
    assert NO_FEES.charge(1_000_000) == 0


@pytest.mark.parametrize("fees", [NO_FEES, HKEX_2025])
@pytest.mark.parametrize("cross_spread", [True, False])
def test_rewards_ledger_and_cash_agree(synthetic, rng, fees, cross_spread):
    """Three independent tallies of the same episode have to give one number."""
    config = EnvConfig(max_position=300, fees=fees, cross_spread=cross_spread, episode_steps=50)
    env = LOBEnv(synthetic.book, config)
    for start in env.episode_starts():
        total = play(env, rng.uniform(-1, 1, 50), start)
        assert env.position == 0, "episodes must end flat"
        assert env.ledger.net == pytest.approx(env.cash)
        assert total == pytest.approx(env.cash * 1e4 / (300 * env.book.mid[start]))
        assert env.ledger.spread >= 0


def test_doing_nothing_costs_nothing(synthetic):
    env = LOBEnv(synthetic.book, EnvConfig(fees=HKEX_2025))
    assert play(env, np.zeros(200)) == 0
    assert env.ledger.trades == 0


def test_long_and_short_mirror_each_other(synthetic, rng):
    env = LOBEnv(synthetic.book, EnvConfig(cross_spread=False, episode_steps=50))
    actions = rng.uniform(-1, 1, 50)
    assert play(env, actions) == pytest.approx(-play(env, -actions))
