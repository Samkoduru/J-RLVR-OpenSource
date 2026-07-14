"""Re-exports the test/demo doubles from `j_rlvr.testing` under the
conventional `tests/fakes.py` name, and is the place to add test-only doubles
that don't belong in the shipped package.
"""

from __future__ import annotations

from j_rlvr.testing import FakeLens, FakeTokenizer

__all__ = ["FakeLens", "FakeTokenizer"]
