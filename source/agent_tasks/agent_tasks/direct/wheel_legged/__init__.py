"""Register flat-ground tasks for every valid wheel-legged model profile.

Adding or editing a versioned bundle under ``agent_world/assets/robots`` is
enough to add a new selectable task; no code in this package needs to change.
"""
from __future__ import annotations

import logging

import gymnasium as gym

from agent_world.robots import ProfileError, discover_profiles

from .agents.rsl_rl_ppo_cfg import WheelLeggedFlatPPORunnerCfg
from .env import get_profile_env_class
from .env_cfg import (
    WheelLeggedFlatEnvCfg,
    WheelLeggedFlatFineTuneEnvCfg,
    WheelLeggedFlatPlayEnvCfg,
)

logger = logging.getLogger(__name__)

REGISTERED_WHEEL_LEGGED_PROFILES: dict[str, str] = {}
# The current V2 training task uses the SCUT-inspired standing/movement
# fine-tuning config.  V1 and all Play tasks retain their original setup.
TRAINING_ENV_CFG_BY_PROFILE: dict[str, str] = {
    "wheel_legged_v2": "WheelLeggedFlatFineTuneEnvCfg",
}


def _register_profile_tasks() -> None:
    for profile in discover_profiles():
        try:
            profile.validate_flat_task_layout()
        except ProfileError as exc:
            logger.warning("Profile %s is not compatible with the flat task: %s", profile.profile_id, exc)
            continue
        env_cls = get_profile_env_class(profile.profile_id)
        entry_point = f"{__name__}.env:{env_cls.__name__}"
        train_task = f"{profile.task_prefix}-Flat-v0"
        play_task = f"{profile.task_prefix}-Flat-Play-v0"
        train_env_cfg = TRAINING_ENV_CFG_BY_PROFILE.get(
            profile.profile_id, "WheelLeggedFlatEnvCfg"
        )
        gym.register(
            id=train_task,
            entry_point=entry_point,
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.env_cfg:{train_env_cfg}",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:WheelLeggedFlatPPORunnerCfg",
            },
        )
        gym.register(
            id=play_task,
            entry_point=entry_point,
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.env_cfg:WheelLeggedFlatPlayEnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:WheelLeggedFlatPPORunnerCfg",
            },
        )
        REGISTERED_WHEEL_LEGGED_PROFILES[profile.profile_id] = train_task
        logger.info(
            "Registered wheel-legged tasks for %s: %s, %s",
            profile.profile_id,
            train_task,
            play_task,
        )


_register_profile_tasks()

__all__ = [
    "REGISTERED_WHEEL_LEGGED_PROFILES",
    "WheelLeggedFlatEnvCfg",
    "WheelLeggedFlatFineTuneEnvCfg",
    "WheelLeggedFlatPlayEnvCfg",
    "WheelLeggedFlatPPORunnerCfg",
]
