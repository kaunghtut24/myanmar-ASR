from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from backend.engines.asr_engine import NaraSarASREngine
from backend.engines.onnx_ctc_asr import OnnxCtcASREngine, greedy_ctc_decode
from backend.engines.sts_engine import OnnxStsEngine, cosine_similarity, mean_pool


def logits_for_ids(ids: list[int], vocab_size: int) -> np.ndarray:
    logits = np.zeros((1, len(ids), vocab_size), dtype=np.float32)
    for step, token_id in enumerate(ids):
        logits[0, step, token_id] = 10.0
    return logits


# -------------------------------------------------------------------- CTC


def test_greedy_ctc_decode_collapses_repeats_and_blanks():
    vocab = {"<pad>": 0, "မ": 1, "င်": 2, "ဂ": 3}
    logits = logits_for_ids([1, 1, 0, 2, 2, 3], len(vocab))

    assert greedy_ctc_decode(logits, vocab) == "မင်ဂ"


def test_greedy_ctc_decode_handles_empty_and_3d():
    vocab = {"<pad>": 0, "a": 1}

    assert greedy_ctc_decode(np.zeros((0, 2), dtype=np.float32), vocab) == ""
    assert greedy_ctc_decode(logits_for_ids([1, 0, 1], 2), vocab) == "aa"


class FakeCtcSession:
    def __init__(self, logits):
        self._logits = logits
        self.seen_shape = None

    def get_inputs(self):
        return [SimpleNamespace(name="input_values")]

    def run(self, _outputs, feeds):
        self.seen_shape = feeds["input_values"].shape
        return [self._logits]


def test_onnx_ctc_engine_transcribes_with_fake_session(tmp_path):
    model_dir = tmp_path / "sar-ft"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"fake-onnx")
    vocab = {"<pad>": 0, "မ": 1, "င်": 2}
    (model_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8"
    )
    wav_path = tmp_path / "in.wav"
    sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000)
    session = FakeCtcSession(logits_for_ids([1, 0, 2], len(vocab)))
    engine = OnnxCtcASREngine(model_dir, session_factory=lambda _p: session)

    result = engine.transcribe(wav_path)

    assert result.text == "မင်"
    assert result.backend == "onnx-ctc-finetuned"
    assert result.duration_seconds == pytest.approx(1.0)
    assert session.seen_shape == (1, 16000)


def test_onnx_ctc_engine_missing_files(tmp_path):
    engine = OnnxCtcASREngine(tmp_path / "empty")

    assert engine.is_ready() is False
    assert {p.name for p in engine.missing_files()} == {"model.onnx", "vocab.json"}


def test_nara_engine_delegates_to_onnx_export(tmp_path):
    model_dir = tmp_path / "sar-ft"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"fake-onnx")
    (model_dir / "vocab.json").write_text("{}", encoding="utf-8")

    engine = NaraSarASREngine(model_dir=model_dir)

    assert engine._is_onnx_export is True
    assert engine.missing_files() == []
    assert engine.is_ready() is True


def test_nara_engine_upstream_dir_unchanged(tmp_path):
    engine = NaraSarASREngine(model_dir=tmp_path / "upstream")

    assert engine._is_onnx_export is False
    assert engine.is_ready() is False


# -------------------------------------------------------------------- STS


def test_mean_pool_ignores_padding():
    embeddings = np.array([[[1.0, 3.0], [3.0, 5.0], [99.0, 99.0]]], dtype=np.float32)

    pooled = mean_pool(embeddings, [[1, 1, 0]])

    assert pooled.tolist() == [[2.0, 4.0]]


def test_cosine_similarity_basics():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids
        self.attention_mask = [1] * len(ids)


class FakeTokenizer:
    pad_id = 0

    def encode_batch(self, texts):
        return [FakeEncoding([1, 2, 3][: len(text) % 3 + 1]) for text in texts]


class FakeStsSession:
    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def run(self, _outputs, feeds):
        batch, seq = feeds["input_ids"].shape
        embeddings = np.ones((batch, seq, 4), dtype=np.float32)
        embeddings[:, :, 0] = feeds["input_ids"][:, :seq].astype(np.float32)
        return [embeddings]


def test_onnx_sts_engine_encode_and_similarity(tmp_path):
    model_dir = tmp_path / "sts-ft"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"fake-onnx")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    engine = OnnxStsEngine(
        model_dir,
        session_factory=lambda _p: FakeStsSession(),
        tokenizer_factory=lambda _d: FakeTokenizer(),
    )

    vectors = engine.encode(["မင်္ဂလာပါ", "မင်္ဂလာပါ"])
    assert vectors.shape == (2, 4)
    assert engine.similarity("မင်္ဂလာပါ", "မင်္ဂလာပါ") == pytest.approx(1.0)


def test_onnx_sts_engine_missing_files(tmp_path):
    engine = OnnxStsEngine(tmp_path / "empty")

    assert engine.is_ready() is False
    assert {p.name for p in engine.missing_files()} == {"model.onnx", "tokenizer.json"}
