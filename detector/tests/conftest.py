"""Shared fixtures."""

from pathlib import Path

import pytest
from toy_sources import write_toy_raw_sources


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    return write_toy_raw_sources(tmp_path / "raw")
