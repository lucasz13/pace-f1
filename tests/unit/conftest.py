"""Skip data-dependent unit tests cleanly when optional local silver/posterior datasets are absent."""
from __future__ import annotations

import pytest

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

_NEEDS_SILVER = {"test_gym_env.py", "test_random_vsc.py", "test_sim_calibration.py", "test_wrappers.py"}
_NEEDS_POSTERIOR = {"test_ambiguity.py"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    has_silver = (SILVER_DIR / "laps_clean.parquet").exists()
    has_post = (ARTIFACT_DIR / "pace_models" / "bayes_v2_2023" / "posterior_samples.npz").exists()
    skip_silver = pytest.mark.skip(reason="Requires downloaded silver dataset (see README Quick Start)")
    skip_post = pytest.mark.skip(reason="Requires local pace_models posterior artifact (see README Quick Start)")
    for item in items:
        fname = item.path.name
        if not has_silver and fname in _NEEDS_SILVER:
            item.add_marker(skip_silver)
        elif not has_post and fname in _NEEDS_POSTERIOR:
            item.add_marker(skip_post)
