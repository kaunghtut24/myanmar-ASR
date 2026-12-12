from __future__ import annotations

import logging

from backend import preflight

from conftest import FakeASREngine, FakeMTEngine, FakeTTSEngine


def test_check_disk_space_reports_usage(tmp_path):
    check = preflight.check_disk_space(tmp_path, minimum_gb=0)

    assert check.ok is True
    assert check.total_gb > 0
    assert "GB free" in check.detail


def test_check_disk_space_flags_impossible_minimum(tmp_path):
    check = preflight.check_disk_space(tmp_path, minimum_gb=1_000_000)

    assert check.ok is False


def test_collect_warnings_empty_when_everything_is_ready(tmp_path):
    warnings = preflight.collect_warnings(
        FakeASREngine(),
        FakeMTEngine(),
        FakeTTSEngine(),
        minimum_free_gb=0,
        root=tmp_path,
    )

    assert warnings == []


def test_collect_warnings_names_missing_models(tmp_path):
    warnings = preflight.collect_warnings(
        FakeASREngine(ready=False),
        FakeMTEngine(available=False),
        FakeTTSEngine(nara_ready=False),
        minimum_free_gb=0,
        root=tmp_path,
    )

    joined = " ".join(warnings)
    assert "Nara SAR" in joined
    assert "Hy-MT3" in joined
    assert "Nara Mini" in joined
    assert "setup_models.py" in joined


def test_collect_warnings_includes_low_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(
        preflight,
        "check_disk_space",
        lambda *args, **kwargs: preflight.DiskCheck(
            path=tmp_path,
            free_gb=0.5,
            total_gb=100.0,
            minimum_gb=2.0,
        ),
    )

    warnings = preflight.collect_warnings(
        FakeASREngine(), FakeMTEngine(), FakeTTSEngine(), root=tmp_path
    )

    assert any("Low disk space" in warning for warning in warnings)


def test_log_startup_report_logs_warnings(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="nara_hy.preflight")

    warnings = preflight.log_startup_report(
        FakeASREngine(ready=False),
        FakeMTEngine(available=False),
        FakeTTSEngine(nara_ready=False),
        minimum_free_gb=0,
        root=tmp_path,
    )

    assert warnings
    assert any("Startup check" in record.message for record in caplog.records)
