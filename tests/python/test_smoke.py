import yamb_env


def test_import_exposes_versions() -> None:
    assert yamb_env.__version__ == "0.1.0"
    assert yamb_env.RULES_VERSION == "hr-5d-v1"
