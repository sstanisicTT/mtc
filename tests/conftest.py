import sys
from pathlib import Path

# Add source/host/ to path so tests can import project modules
sys.path.insert(0, str(Path(__file__).parent.parent / "source" / "host"))

import pytest
from nodes import Struct


@pytest.fixture(autouse=True)
def reset_struct_counter():
    """Reset Struct auto-naming counter before each test for deterministic names."""
    Struct._counter = 0
    yield
