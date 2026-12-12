from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import setup_models as sm


def make_args(**overrides) -> argparse.Namespace:
    base = {
        "mt_backend": "gguf",
        "gguf_quant": "Q4_K_M",
        "include_howard": False,
        "include_fp32": False,
        "skip_stt": False,
        "skip_tts": False,
        "skip_mt": False,
        "install_requirements": False,
        "models_dir": Path("models"),
        "dry_run": False,
        "ignore_disk_check": False,
        "retries": 3,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_pick_gguf_prefers_verified_filename():
    files = ["Hy-MT3-7B-Q4_K_M.gguf", "Hy-MT3-7B-Q8_0.gguf"]

    assert sm.pick_gguf(files, "Q4_K_M") == "Hy-MT3-7B-Q4_K_M.gguf"


def test_pick_gguf_falls_back_to_unique_quant_match():
    files = ["README.md", "hy-mt3-7b-q4_k_m-00001-of-00002.gguf"]

    assert sm.pick_gguf(files, "Q4_K_M") == "hy-mt3-7b-q4_k_m-00001-of-00002.gguf"


def test_pick_gguf_returns_none_when_ambiguous_or_missing():
    assert sm.pick_gguf(["a-Q4_K_M.gguf", "b-Q4_K_M.gguf"], "Q4_K_M") is None
    assert sm.pick_gguf(["Hy-MT3-7B-Q8_0.gguf"], "Q4_K_M") is None


def test_estimate_reflects_selected_components():
    base = sm.estimate_plan_gb(make_args())
    assert base == 0.5 + 0.8 + 5.2

    assert sm.estimate_plan_gb(make_args(include_fp32=True)) > base
    assert sm.estimate_plan_gb(make_args(include_howard=True)) > base
    assert sm.estimate_plan_gb(make_args(mt_backend="transformers")) == 0.5 + 0.8 + 16.0
    assert sm.estimate_plan_gb(make_args(gguf_quant="Q8_0")) == pytest.approx(
        0.5 + 0.8 + 8.8
    )


def test_estimate_can_skip_components():
    args = make_args(skip_stt=True, skip_tts=True, include_howard=True)

    assert sm.estimate_plan_gb(args) == 5.2 + 2.5


def test_build_checks_lists_core_files(tmp_path):
    checks = sm.build_checks(make_args(), tmp_path)
    labels = {check.label for check in checks}

    assert "nara-sar/transcribe.py" in labels
    assert "nara-sar/onnx/acoustic.onnx" in labels
    assert "nara-mini-v1/synthesize.py" in labels
    assert "nara-mini-v1/frontend/nara_frontend.py" in labels
    assert "nara-mini-v1/onnx/shoon/encoder.onnx" in labels
    assert any("Q4_K_M" in label for label in labels)
    assert not any("acoustic-fp32" in label for label in labels)


def test_build_checks_includes_optional_models(tmp_path):
    args = make_args(
        mt_backend="transformers",
        include_fp32=True,
        include_howard=True,
    )
    labels = {check.label for check in sm.build_checks(args, tmp_path)}

    assert "nara-sar/onnx/acoustic-fp32.onnx" in labels
    assert "hy-mt3-7b/config.json" in labels
    assert "hy-mt3-7b/*.safetensors" in labels
    assert "howard-0.6b/*.safetensors" in labels


def test_build_checks_allows_empty_frontend_init(tmp_path):
    checks = {check.label: check for check in sm.build_checks(make_args(), tmp_path)}

    init_check = checks["nara-mini-v1/frontend/__init__.py"]
    assert init_check.min_bytes == 0
    assert sm.check_ok(init_check) is False

    init_check.path.parent.mkdir(parents=True, exist_ok=True)
    init_check.path.write_bytes(b"")
    assert sm.check_ok(init_check) is True


def test_find_local_gguf_prefers_exact_then_glob(tmp_path):
    assert sm.find_local_gguf(tmp_path, "Q4_K_M") is None

    fallback = tmp_path / "Hy-MT3-7B-Q4_K_M-00001-of-00002.gguf"
    fallback.write_bytes(b"x")
    assert sm.find_local_gguf(tmp_path, "Q4_K_M") == fallback

    exact = tmp_path / "Hy-MT3-7B-Q4_K_M.gguf"
    exact.write_bytes(b"x")
    assert sm.find_local_gguf(tmp_path, "Q4_K_M") == exact


def test_check_ok_enforces_minimum_size(tmp_path):
    small = tmp_path / "small.bin"
    small.write_bytes(b"1234")

    assert sm.check_ok(sm.Check("small", small, min_bytes=4))
    assert not sm.check_ok(sm.Check("small", small, min_bytes=5))
    assert not sm.check_ok(sm.Check("missing", tmp_path / "missing.bin"))


def test_check_ok_supports_any_glob(tmp_path):
    (tmp_path / "model-00001.safetensors").write_bytes(b"x" * 8)

    check = sm.Check(
        "weights",
        tmp_path / "model.safetensors",
        min_bytes=4,
        any_glob="*.safetensors",
    )
    assert sm.check_ok(check)

    too_big = sm.Check(
        "weights",
        tmp_path / "model.safetensors",
        min_bytes=16,
        any_glob="*.safetensors",
    )
    assert not sm.check_ok(too_big)


def test_verify_checks_reports_failure(tmp_path, capsys):
    missing = sm.Check("missing-file", tmp_path / "nope.bin")

    assert sm.verify_checks([missing]) is False
    output = capsys.readouterr().out
    assert "[FAIL] missing-file" in output


def test_dry_run_does_not_create_destination(tmp_path, capsys):
    destination = tmp_path / "models"

    code = sm.main(
        ["--dry-run", "--ignore-disk-check", "--models-dir", str(destination)]
    )

    assert code == 0
    assert not destination.exists()
    output = capsys.readouterr().out
    assert "Nara SAR" in output
    assert "Nara Mini v1" in output
    assert "Q4_K_M" in output
    assert "No files were written." in output


def test_dry_run_with_nothing_selected(tmp_path, capsys):
    code = sm.main(
        [
            "--dry-run",
            "--skip-stt",
            "--skip-tts",
            "--skip-mt",
            "--models-dir",
            str(tmp_path / "models"),
        ]
    )

    assert code == 0
    assert "Nothing to download." in capsys.readouterr().out


def test_parse_args_rejects_bad_retry_count():
    try:
        sm.parse_args(["--retries", "0"])
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover
        raise AssertionError("expected argparse to reject --retries 0")


def test_tts_download_skips_training_weights_and_packages(tmp_path, monkeypatch):
    seen: dict[str, object] = {}

    def fake_snapshot(repo_id, target, attempts, allow_patterns=None):
        seen["repo"] = repo_id
        seen["patterns"] = list(allow_patterns or [])
        return target

    monkeypatch.setattr(sm, "download_snapshot", fake_snapshot)

    sm.download_tts(tmp_path, make_args())

    assert seen["repo"] == sm.NARA_MINI_REPO
    patterns = seen["patterns"]
    assert "onnx/*" in patterns
    assert "frontend/*" in patterns
    assert not any("weights" in pattern for pattern in patterns)
    assert not any("packages" in pattern for pattern in patterns)

