"""Shared pytest configuration."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from polypolarism.compat.profile import PANDERA_PRE_0_36, POLARS_1_X, use_profiles


@pytest.fixture(autouse=True)
def _version_profile(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run ``@pytest.mark.polars1`` / ``@pytest.mark.pandera_pre036`` tests
    under that profile instead of the default (newest) one (ADR-0011)."""
    polars = POLARS_1_X if request.node.get_closest_marker("polars1") else None
    pandera = PANDERA_PRE_0_36 if request.node.get_closest_marker("pandera_pre036") else None
    with use_profiles(polars=polars, pandera=pandera):
        yield
