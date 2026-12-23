"""The numbers in the README have to come out of the files in this repository."""

import pytest

from lob_gym import v1
from lob_gym.experiment import Experiment
from lob_gym.report import load_results, score_economics, score_switch, score_test


@pytest.fixture(scope="module")
def pulse():
    return Experiment.load("pulse")


def test_v2_results_reproduce(pulse):
    # The README rounds to 0.1. A looser match would hide a change, a tighter one would
    # trip over float differences between CPUs.
    published = load_results()["pulse"]["test"]
    for scenario, policies in score_test(pulse).items():
        for policy, result in policies.items():
            for key in ("net", "gross", "spread", "fees", "trades"):
                assert result[key] == pytest.approx(published[scenario][policy][key], abs=0.1)


def test_switch_results_reproduce(pulse):
    published = load_results()["pulse"]["switch"]
    for agent, result in score_switch(pulse).items():
        for key in ("net", "trades"):
            assert result[key] == pytest.approx(published[agent][key], abs=0.1)


def test_v2_economics_reproduce(pulse):
    published = load_results()["pulse"]["economics"]
    economics = score_economics(pulse)
    assert economics["round_trip_bps"] == pytest.approx(published["round_trip_bps"], abs=1e-3)
    for now, then in zip(economics["moves"], published["moves"], strict=True):
        assert now["move_bps"] == pytest.approx(then["move_bps"], abs=1e-3)


def test_v1_rule_reproduces():
    df = v1.load()
    assert len(df) == 153_542
    result = v1.score(df, v1.rule_actions(df))
    assert result["reward"] == pytest.approx(-7_368_180.35)
    assert result["trades"] == 65_939


@pytest.mark.parametrize(
    ("checkpoint", "reward", "trades"),
    [("best_model.zip", -638.1082, 38), ("sac_lob_agent.zip", -8_238_206.04, 124_713)],
)
def test_v1_agents_reproduce(checkpoint, reward, trades):
    pytest.importorskip("stable_baselines3")
    df = v1.load()
    result = v1.score(df, v1.agent_actions(df, checkpoint))
    assert result["reward"] == pytest.approx(reward, rel=1e-6)
    assert result["trades"] == trades
