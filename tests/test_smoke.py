"""Smoke test: the package imports and the pytest/ruff toolchain is wired up."""

import study_assistant


def test_package_imports() -> None:
    assert study_assistant.__version__
