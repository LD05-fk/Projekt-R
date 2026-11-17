"""Brzo okružje za igru Yamb (hrvatska verzija, 5 kockica, 4 stupca)."""

import gymnasium

from yamb_env import _core, actions, constants, errors, seeding
from yamb_env.env import YambEnv
from yamb_env.vec_env import YambVecEnv

__version__: str = _core.__version__
RULES_VERSION: str = _core.RULES_VERSION

__all__ = [
    "RULES_VERSION",
    "YambEnv",
    "YambVecEnv",
    "__version__",
    "actions",
    "constants",
    "errors",
    "seeding",
]

gymnasium.register(id="Yamb-v1", entry_point="yamb_env.env:YambEnv")
