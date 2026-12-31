"""Pytest hooks for strict zero-skip CI enforcement when CI_FAIL_ON_SKIP=1."""
from __future__ import annotations

import os
import pytest


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if os.environ.get("CI_FAIL_ON_SKIP", "").strip() != "1":
        return
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    if tr is None:
        return
    skipped = tr.stats.get("skipped", [])
    if skipped:
        tr.write_line(
            f"\nCI_FAIL_ON_SKIP=1: failing session because {len(skipped)} test(s) were skipped.",
            red=True,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
