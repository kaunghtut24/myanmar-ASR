from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from backend import training
from backend.training_data import write_jsonl

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    return path


# ------------------------------------------------------------------ config


def test_sar_config_defaults_and_plan():
    config = training.SarTrainConfig()

    config.validate()
    plan = config.plan(example_count=12)

    assert plan["task"] == "sar"
    assert plan["examples"] == 12
    assert plan["lora"]["r"] == 16
    assert plan["lora"]["task_type"] == "SEQ_CLS"
    assert plan["adapter_dir"].endswith("adapter")


def test_sts_config_defaults_and_plan():
    config = training.StsTrainConfig()

    config.validate()
    plan = config.plan(example_count=40)

    assert plan["task"] == "sts"
    assert plan["max_length"] == 128
    assert plan["lora"]["task_type"] == "FEATURE_EXTRACTION"


@pytest.mark.parametrize(
    "config",
    [
        training.SarTrainConfig(epochs=0),
        training.SarTrainConfig(batch_size=0),
        training.SarTrainConfig(lora_rank=0),
        training.SarTrainConfig(eval_split=0.9),
        training.StsTrainConfig(batch_size=1),
        training.StsTrainConfig(max_length=4),
        training.StsTrainConfig(temperature=0),
    ],
)
def test_config_validation_rejects_bad_values(config):
    with pytest.raises(ValueError):
        config.validate()


# ---------------------------------------------------------------- datasets


def test_load_sar_dataset_skips_missing_audio(tmp_path):
    data_dir = tmp_path / "data"
    write_wav(data_dir / "myanmar_sar" / "audio" / "a.wav")
    write_jsonl(
        data_dir / "myanmar_sar" / "transcripts.jsonl",
        [
            {"audio": "a.wav", "source": "မင်္ဂလာပါ", "task": "sar",
             "timestamp": "2026-01-01T00:00:00+00:00"},
            {"audio": "missing.wav", "source": "x", "task": "sar",
             "timestamp": "2026-01-01T00:00:00+00:00"},
            {"audio": "a.wav", "source": "  ", "task": "sar",
             "timestamp": "2026-01-01T00:00:00+00:00"},
        ],
    )

    examples = training.load_sar_dataset(data_dir)

    assert len(examples) == 1
    assert examples[0].text == "မင်္ဂလာပါ"
    assert examples[0].audio.name == "a.wav"


def test_load_sts_dataset_dedupes_and_skips_identical(tmp_path):
    data_dir = tmp_path / "data"
    write_jsonl(
        data_dir / "myanmar_sts" / "pairs.jsonl",
        [
            {"source": "မင်္ဂလာပါ", "target": "Hello"},
            {"source": "မင်္ဂလာပါ", "target": "Hello"},
            {"source": "same", "target": "same"},
            {"source": "ကျေးဇူးတင်ပါတယ်", "target": "Thank you"},
        ],
    )

    examples = training.load_sts_dataset(data_dir)

    assert [(e.anchor, e.positive) for e in examples] == [
        ("မင်္ဂလာပါ", "Hello"),
        ("ကျေးဇူးတင်ပါတယ်", "Thank you"),
    ]


# ------------------------------------------------------------- deps guard


def test_train_without_torch_raises_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(training.TrainingDepsMissing, match="requirements-train"):
        training.train_sar(training.SarTrainConfig())
    with pytest.raises(training.TrainingDepsMissing, match="requirements-train"):
        training.train_sts(training.StsTrainConfig())
    with pytest.raises(training.TrainingDepsMissing, match="requirements-train"):
        training.merge_and_export_sar(training.SarTrainConfig())


# ------------------------------------------------------------- verification


def make_export(dir_path: Path, task: str) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "model.onnx").write_bytes(b"onnx-bytes")
    if task == "sar":
        (dir_path / "vocab.json").write_text("{}", encoding="utf-8")
        (dir_path / "config.json").write_text("{}", encoding="utf-8")
    else:
        (dir_path / "tokenizer.json").write_text("{}", encoding="utf-8")
        (dir_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return dir_path


def test_verify_export_passes_for_complete_dirs(tmp_path):
    sar_dir = make_export(tmp_path / "sar", "sar")
    sts_dir = make_export(tmp_path / "sts", "sts")

    assert all(c["ok"] for c in training.verify_export(sar_dir, "sar"))
    assert all(c["ok"] for c in training.verify_export(sts_dir, "sts"))


def test_verify_export_fails_for_empty_dir(tmp_path):
    checks = training.verify_export(tmp_path / "empty", "sar")

    assert checks
    assert not any(c["ok"] for c in checks)


def test_find_trained_models(tmp_path):
    make_export(tmp_path / "nara-sar-finetuned", "sar")
    (tmp_path / "sts-myanmar").mkdir()

    found = training.find_trained_models(tmp_path)

    assert found["sar"] == tmp_path / "nara-sar-finetuned"
    assert found["sts"] is None


def test_gguf_export_is_explicitly_skipped_for_encoders():
    status = training._gguf_status()

    assert status["status"] == "skipped"
    assert "causal-LM" in status["reason"]


# -------------------------------------------------------------------- CLIs


def test_train_sar_cli_dry_run(tmp_path, capsys):
    module = load_script("train_sar")

    assert module.main(["--dry-run", "--data-dir", str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert '"task": "sar"' in out


def test_train_sts_cli_dry_run(tmp_path, capsys):
    module = load_script("train_sts")

    assert module.main(["--dry-run", "--data-dir", str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert '"task": "sts"' in out


def test_train_cli_rejects_invalid_config(tmp_path):
    module = load_script("train_sar")

    assert module.main(["--dry-run", "--epochs", "0"]) == 2


def test_train_cli_parse_args_defaults():
    sar_args = load_script("train_sar").parse_args([])
    sts_args = load_script("train_sts").parse_args([])

    assert sar_args.model_id == training.DEFAULT_SAR_MODEL_ID
    assert sts_args.model_id == training.DEFAULT_STS_MODEL_ID
    assert sts_args.batch_size == 32
