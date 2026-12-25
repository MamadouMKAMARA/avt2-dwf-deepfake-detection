"""Tests for the git provenance helper."""

from __future__ import annotations

import re

from avt2_dwf.utils.git import git_sha


def test_git_sha_outside_a_repo_is_none(tmp_path) -> None:
    assert git_sha(tmp_path) is None


def test_git_sha_is_hex_or_none() -> None:
    """Inside the project clone: a 40-hex SHA (None if git or .git is unavailable)."""
    sha = git_sha()
    assert sha is None or re.fullmatch(r"[0-9a-f]{40}", sha)
