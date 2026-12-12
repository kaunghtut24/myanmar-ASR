"""ONNX CTC speech recognition for fine-tuned SAR exports.

Stage 2 exports a merged wav2vec2-style CTC model to ``model.onnx`` plus
tokenizer files. This engine runs that export directly with ONNX Runtime and
a greedy CTC decode, exposing the same surface as the Nara SAR subprocess
engine. The upstream `transcribe.py` runner is still preferred when present;
see ``NaraSarASREngine``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.engines.asr_engine import ASRError, ASRExecutionError, ASRResult

logger = logging.getLogger("nara_hy.onnx_ctc")


def greedy_ctc_decode(logits: Any, vocab: dict[str, int]) -> str:
    """Greedy-decode CTC logits (T, V) or (1, T, V) into text.

    ``vocab`` maps token strings to ids. Blank id 0 (or ``<blank>``) is
    dropped, repeats collapse, and unknown tokens are skipped. Pure NumPy
    logic so it is unit-testable without a model.
    """
    import numpy as np

    array = np.asarray(logits)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2 or array.size == 0:
        return ""
    ids = array.argmax(axis=1)
    inverse = {index: token for token, index in vocab.items()}
    blank = vocab.get("<blank>", vocab.get("<pad>", 0))
    pieces: list[str] = []
    previous = -1
    for token_id in ids.tolist():
        token_id = int(token_id)
        if token_id != previous and token_id != blank:
            pieces.append(inverse.get(token_id, ""))
        previous = token_id
    return "".join(pieces).strip()


def load_vocab(model_dir: Path) -> dict[str, int]:
    """Load a token -> id vocab from vocab.json or tokenizer.json."""
    vocab_path = model_dir / "vocab.json"
    if vocab_path.is_file():
        raw = json.loads(vocab_path.read_text(encoding="utf-8"))
        return {str(token): int(index) for token, index in raw.items()}
    tokenizer_path = model_dir / "tokenizer.json"
    if tokenizer_path.is_file():
        raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        vocab = raw.get("model", {}).get("vocab", {})
        return {str(token): int(index) for token, index in vocab.items()}
    return {}


class OnnxCtcASREngine:
    """Transcribes with a fine-tuned ONNX CTC export (greedy decode)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        session_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "model.onnx"
        self._session_factory = session_factory
        self._session: Any = None
        self._vocab: dict[str, int] | None = None

    def required_files(self) -> tuple[Path, ...]:
        return (self.model_path, self.model_dir / "vocab.json")

    def missing_files(self) -> list[Path]:
        missing = []
        if not self.model_path.is_file():
            missing.append(self.model_path)
        if not (self.model_dir / "vocab.json").is_file() and not (
            self.model_dir / "tokenizer.json"
        ).is_file():
            missing.append(self.model_dir / "vocab.json")
        return missing

    def is_ready(self) -> bool:
        return not self.missing_files()

    def _get_session(self) -> Any:
        if self._session is None:
            if self._session_factory is not None:
                self._session = self._session_factory(self.model_path)
            else:
                try:
                    import onnxruntime as ort
                except ImportError as exc:
                    raise ASRExecutionError(
                        "onnxruntime is not installed; cannot run the "
                        "fine-tuned ONNX ASR model."
                    ) from exc
                self._session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
        return self._session

    def _get_vocab(self) -> dict[str, int]:
        if self._vocab is None:
            self._vocab = load_vocab(self.model_dir)
            if not self._vocab:
                raise ASRExecutionError(
                    f"No tokenizer vocabulary found in {self.model_dir}."
                )
        return self._vocab

    def transcribe(self, wav_path: Path) -> ASRResult:
        """Transcribe a normalized 16 kHz mono WAV file."""
        wav_path = Path(wav_path)
        if not wav_path.exists():
            raise ASRError(f"Audio file not found: {wav_path.name}")
        missing = self.missing_files()
        if missing:
            raise ASRExecutionError(
                "Fine-tuned ONNX ASR model is incomplete. Missing: "
                + ", ".join(path.name for path in missing)
            )
        try:
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover - core dependency
            raise ASRExecutionError("soundfile is not installed.") from exc

        audio, rate = sf.read(wav_path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1).astype("float32")
        session = self._get_session()
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: mono[None, :]})
        text = greedy_ctc_decode(outputs[0], self._get_vocab())
        return ASRResult(
            text=text,
            duration_seconds=len(mono) / rate if rate else None,
            backend="onnx-ctc-finetuned",
        )
