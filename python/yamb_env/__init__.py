"""Brzo okružje za igru Yamb (hrvatska verzija, 5 kockica, 4 stupca)."""

from yamb_env import _core, actions, constants, errors, seeding

__version__: str = _core.__version__
RULES_VERSION: str = _core.RULES_VERSION

__all__ = [
    "RULES_VERSION",
    "__version__",
    "actions",
    "constants",
    "errors",
    "seeding",
]
