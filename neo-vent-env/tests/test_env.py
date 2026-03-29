import pytest
from env.neovent_env import NeoVentEnv
from env.models import Action, Observation, Reward, EnvironmentState


@pytest.mark.parametrize("task_id", ["task_easy", "task_medium", "task_hard"])
def test_reset_step_state(task_id):
    env = NeoVentEnv()
    obs = env.reset(task_id)
    assert isinstance(obs, Observation)

    action = Action(delta_fio2=-0.02)
    obs2, reward, done, info = env.step(action)

    assert isinstance(obs2, Observation)
    assert isinstance(reward, Reward)
    assert isinstance(done, bool)
    assert isinstance(info, dict)

    state = env.state()
    assert isinstance(state, EnvironmentState)
    assert state.task_id == task_id
