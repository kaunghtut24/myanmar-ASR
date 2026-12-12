from __future__ import annotations

from pathlib import Path

import pytest
from backend.paths import PathContainmentError, is_within, safe_file, safe_join


def test_safe_join_keeps_paths_inside_root(tmp_path):
    target = safe_join(tmp_path, "nested", "file.wav")

    assert target == (tmp_path / "nested" / "file.wav").resolve()
    assert is_within(tmp_path, target)


@pytest.mark.parametrize(
    "name",
    [
        "..",
        "../outside.wav",
        "nested/../../outside.wav",
    ],
)
def test_safe_join_rejects_parent_traversal(tmp_path, name):
    with pytest.raises(PathContainmentError):
        safe_join(tmp_path, name)


def test_safe_join_rejects_absolute_paths(tmp_path):
    assert not is_within(tmp_path, Path("/etc/passwd"))
    with pytest.raises(PathContainmentError):
        safe_join(tmp_path, "/etc/passwd")


def test_safe_file_returns_only_existing_contained_files(tmp_path):
    valid = tmp_path / "tts_0123456789.wav"
    valid.write_bytes(b"RIFF")

    assert safe_file(tmp_path, valid.name) == valid.resolve()
    assert safe_file(tmp_path, "missing.wav") is None
    assert safe_file(tmp_path, "../escaped.wav") is None
