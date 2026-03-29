from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from env.neovent_env import NeoVentEnv
from env.models import Action, Observation, Reward, EnvironmentState


class OpenEnvAdapter:
    """
    OpenEnv-style adapter for RL training loops.

    This keeps the core NeoVentEnv intact and exposes a minimal reset/step
    interface that returns plain dict observations and scalar rewards.
    """

    def __init__(self, data_path: str = "data/patients.csv", openenv_path: str = "openenv.yaml"):
        self.env = NeoVentEnv(data_path=data_path)
        self._metadata = self._load_metadata(openenv_path)

    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    def reset(self, task_id: str = "task_easy") -> Dict[str, Any]:
        obs = self.env.reset(task_id)
        return self._serialize_observation(obs)

    def step(self, action: Dict[str, Any] | Action) -> tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if isinstance(action, dict):
            action = Action(**action)

        obs, reward, done, info = self.env.step(action)
        info = dict(info)
        info["reward_breakdown"] = reward.breakdown
        return self._serialize_observation(obs), float(reward.total), bool(done), info

    def state(self) -> Dict[str, Any]:
        return self.env.state().model_dump()

    def _serialize_observation(self, obs: Observation) -> Dict[str, Any]:
        return obs.model_dump()

    def _load_metadata(self, openenv_path: str) -> Dict[str, Any]:
        path = Path(openenv_path)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)
