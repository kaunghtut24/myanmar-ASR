"""ONNX sentence-embedding engine for fine-tuned Myanmar STS exports.

Stage 2 exports a merged multilingual encoder to ``model.onnx`` plus Hugging
Face tokenizer files. This engine embeds text with mean pooling and exposes
cosine similarity helpers. The STS engine is optional infrastructure for the
fine-tuning pipeline; the studio UI does not call it yet. Tokenization uses
the `tokenizers` package (installed with the training requirements), so the
engine degrades to a clear error when it is absent.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger("nara_hy.sts")


class STSError(Exception):
    """Base class for STS failures that are safe to surface."""


class STSModelNotReady(STSError):
    """Required fine-tuned STS files are missing."""


def mean_pool(token_embeddings: Any, attention_mask: Any) -> Any:
    """Masked mean pooling over the sequence axis of (batch, seq, dim)."""
    import numpy as np

    embeddings = np.asarray(token_embeddings, dtype=np.float32)
    mask = np.asarray(attention_mask, dtype=np.float32)
    if embeddings.ndim != 3:
        raise STSError("Expected token embeddings with shape (batch, seq, dim).")
    weights = mask[:, :, None]
    summed = (embeddings * weights).sum(axis=1)
    counts = np.clip(weights.sum(axis=1), 1e-9, None)
    return summed / counts


def cosine_similarity(left: Any, right: Any) -> float:
    """Cosine similarity between two embedding vectors."""
    import numpy as np

    a = np.asarray(left, dtype=np.float32).ravel()
    b = np.asarray(right, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class OnnxStsEngine:
    """Embeds sentences with a fine-tuned ONNX encoder export."""

    def __init__(
        self,
        model_dir: Path,
        *,
        session_factory: Callable[[Path], Any] | None = None,
        tokenizer_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "model.onnx"
        self._session_factory = session_factory
        self._tokenizer_factory = tokenizer_factory
        self._session: Any = None
        self._tokenizer: Any = None

    def required_files(self) -> tuple[Path, ...]:
        return (self.model_path, self.model_dir / "tokenizer.json")

    def missing_files(self) -> list[Path]:
        return [path for path in self.required_files() if not path.is_file()]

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
                    raise STSModelNotReady(
                        "onnxruntime is not installed; cannot run the "
                        "fine-tuned ONNX STS model."
                    ) from exc
                self._session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
        return self._session

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            if self._tokenizer_factory is not None:
                self._tokenizer = self._tokenizer_factory(self.model_dir)
            else:
                try:
                    from tokenizers import Tokenizer
                except ImportError as exc:
                    raise STSModelNotReady(
                        "The 'tokenizers' package is not installed. Install "
                        "the training requirements (requirements-train.txt) "
                        "or pip install tokenizers."
                    ) from exc
                self._tokenizer = Tokenizer.from_file(
                    str(self.model_dir / "tokenizer.json")
                )
        return self._tokenizer

    def encode(self, texts: list[str]) -> Any:
        """Embed each text; returns an array of shape (len(texts), dim)."""
        if not texts:
            import numpy as np

            return np.zeros((0, 0), dtype=np.float32)
        missing = self.missing_files()
        if missing:
            raise STSModelNotReady(
                "Fine-tuned STS model is not installed in "
                f"{self.model_dir}. Missing: "
                + ", ".join(path.name for path in missing)
            )
        tokenizer = self._get_tokenizer()
        session = self._get_session()
        encoded = tokenizer.encode_batch(list(texts))
        input_ids = [item.ids for item in encoded]
        attention = [item.attention_mask for item in encoded]
        max_len = max(len(ids) for ids in input_ids)
        pad_id = getattr(tokenizer, "pad_id", None) or 0
        ids_array = []
        mask_array = []
        for ids, mask in zip(input_ids, attention, strict=True):
            padding = max_len - len(ids)
            ids_array.append([int(i) for i in ids] + [pad_id] * padding)
            mask_array.append([int(m) for m in mask] + [0] * padding)
        import numpy as np

        inputs = {item.name: None for item in session.get_inputs()}
        feeds: dict[str, Any] = {}
        for name in inputs:
            if "mask" in name or "attention" in name:
                feeds[name] = np.asarray(mask_array, dtype=np.int64)
            else:
                feeds[name] = np.asarray(ids_array, dtype=np.int64)
        outputs = session.run(None, feeds)
        return mean_pool(outputs[0], mask_array)

    def similarity(self, left: str, right: str) -> float:
        """Cosine similarity between two sentences."""
        vectors = self.encode([left, right])
        return cosine_similarity(vectors[0], vectors[1])
