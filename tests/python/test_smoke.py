import tomllib
from pathlib import Path

import yamb_env

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_import_exposes_versions() -> None:
    verzija = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert yamb_env.__version__ == verzija
    assert yamb_env.RULES_VERSION == "hr-5d-v1"
