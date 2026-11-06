"""Skip data-dependent tests until the protected MTOB resources are present."""

from pathlib import Path

import pytest


MTOB_WORDLIST = Path(__file__).parents[1] / "vendor" / "mtob" / "resources" / "wordlist.json"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark tests as skipped when the separately distributed dataset is absent."""
    if MTOB_WORDLIST.exists():
        return
    marker = pytest.mark.skip(reason="MTOB resources are not installed; see the experiment README")
    for item in items:
        item.add_marker(marker)

