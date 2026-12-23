import numpy as np
import pytest

from lob_gym import LOBEnv
from lob_gym.policies import Actor, load_actors, save_actors


@pytest.fixture(scope="module")
def model(synthetic):
    sb3 = pytest.importorskip("stable_baselines3")
    return sb3.SAC(
        "MlpPolicy",
        LOBEnv(synthetic.book),
        policy_kwargs={"net_arch": [16, 8]},
        seed=0,
        device="cpu",
    )


def test_numpy_actor_matches_stable_baselines(model, rng, tmp_path):
    actor = Actor.from_sb3(model)
    save_actors(tmp_path / "actors.npz", {"free/0": actor})
    loaded = load_actors(tmp_path / "actors.npz")["free/0"]
    for obs in rng.uniform(-1, 1, (100, *model.observation_space.shape)).astype(np.float32):
        expected = model.predict(obs, deterministic=True)[0]
        np.testing.assert_allclose(actor(obs), expected, atol=1e-5)
        np.testing.assert_array_equal(actor(obs), loaded(obs))
