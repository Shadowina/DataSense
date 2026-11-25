"""Smoke tests verifying the backend test environment and package imports."""

import sys

import pandas as pd
import pydantic

import datasense
import datasense.profiling


def test_python_version_is_3_12() -> None:
    """Verify tests run under Python 3.12."""
    assert sys.version_info[:2] == (3, 12)


def test_core_dependencies_are_importable() -> None:
    """Verify core Phase 1 dependencies are available."""
    assert pd.__version__
    assert pydantic.__version__


def test_local_package_imports() -> None:
    """Verify local DataSense packages resolve on the configured import path."""
    assert datasense.__version__ == "0.1.0"
    assert datasense.profiling is not None
