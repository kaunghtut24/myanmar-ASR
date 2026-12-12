"""Hy-MT3-7B translation engine with GGUF and Transformers NF4 backends."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import logging
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

from backend.config import settings

logger = logging.getLogger("nara_hy.mt")

PROMPT_TEMPLATE = (
    "Translate the following text into {target_lang}. "
    "Note that you should only output the translated result without any additional "
    "explanation:\n\n{source_text}"
)


class MTError(Exception):
    """Base class for translation errors that are safe to show in the UI."""


class MTModelNotReady(MTError):
    """No usable translation backend or model is available."""


class MTExecutionError(MTError):
    """Generation failed after the backend was loaded."""


def build_hy_mt3_prompt(source_text: str, target_lang: str = "English") -> str:
    """Official Hy-MT3 default translation prompt."""
    return PROMPT_TEMPLATE.format(target_lang=target_lang, source_text=source_text)


def get_optimal_compute_dtype():
    """BF16 on Ampere/Ada, FP16 on older CUDA cards."""
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class HyMT3Engine:
    """Lazy-loading translation engine.

    Backend selection:
      * explicit `MT_BACKEND=gguf` / `transformers`
      * `auto`: prefer a local GGUF file when llama-cpp-python is installed,
        otherwise the Transformers NF4 backend when torch is installed.
    """

    def __init__(
        self,
        backend: str | None = None,
        gguf_dir: Path | None = None,
        local_dir: Path | None = None,
        repo_id: str | None = None,
    ) -> None:
        self._requested_backend = backend
        self.gguf_dir = Path(gguf_dir or settings.mt_gguf_dir)
        self.local_dir = Path(local_dir or settings.mt_local_dir)
        self.repo_id = repo_id or settings.mt_repo_id

        self._lock = threading.RLock()
        self.backend_active: str | None = None
        self.model: Any = None
        self.tokenizer: Any = None
        self.llama_cpp_model: Any = None

    # ------------------------------------------------------------------ state

    @property
    def requested_backend(self) -> str:
        return (self._requested_backend or settings.mt_backend).lower()

    def _find_gguf_file(self) -> Path | None:
        if not self.gguf_dir.exists():
            return None
        ggufs = sorted(self.gguf_dir.glob("*.gguf"))
        if not ggufs:
            return None
        for preference in ("q4_k_m", "q5_k_m", "q6_k", "q8_0", "iq2"):
            for candidate in ggufs:
                if preference in candidate.name.lower():
                    return candidate
        return ggufs[0]

    def is_loaded(self) -> bool:
        return self.model is not None or self.llama_cpp_model is not None

    def resolve_backend(self) -> str:
        requested = self.requested_backend
        gguf_file = self._find_gguf_file()

        if requested == "gguf":
            return "gguf" if gguf_file and _module_available("llama_cpp") else "unavailable"

        if requested == "transformers":
            needs = ("torch", "transformers", "bitsandbytes", "accelerate")
            return "transformers" if all(_module_available(name) for name in needs) else "unavailable"

        if gguf_file and _module_available("llama_cpp"):
            return "gguf"
        if all(
            _module_available(name)
            for name in ("torch", "transformers", "bitsandbytes", "accelerate")
        ):
            return "transformers"
        return "unavailable"

    def readiness(self) -> tuple[bool, str]:
        """Return (ready, human-readable status) without loading the model."""
        if self.is_loaded():
            return True, self.backend_active or "loaded"

        chosen = self.resolve_backend()
        if chosen == "gguf":
            gguf = self._find_gguf_file()
            return True, f"gguf ({gguf.name if gguf else 'unknown'})"
        if chosen == "transformers":
            return True, "transformers-nf4"

        requested = self.requested_backend
        messages: list[str] = []
        if requested in {"auto", "gguf"}:
            if not self._find_gguf_file():
                messages.append(
                    f"No .gguf file found in {self.gguf_dir}. "
                    "Download one with 'python setup_models.py --mt-backend gguf' "
                    "(Hy-MT3-7B-Q4_K_M.gguf recommended)."
                )
            if not _module_available("llama_cpp"):
                messages.append(
                    "The GGUF backend needs llama-cpp-python: "
                    "'pip install -r requirements-gguf.txt'."
                )
        if requested in {"auto", "transformers"}:
            needs = ("torch", "transformers", "bitsandbytes", "accelerate")
            missing = [name for name in needs if not _module_available(name)]
            if missing:
                messages.append(
                    "The Transformers NF4 backend needs "
                    + ", ".join(missing)
                    + ": install CUDA PyTorch and 'pip install -r requirements-mt.txt'."
                )
        if not messages:
            messages.append("No translation backend is available.")
        return False, " ".join(messages)

    def info(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded(),
            "active": self.backend_active,
            "resolved": self.backend_active or self.resolve_backend(),
        }

    # ------------------------------------------------------------------- load

    def load(self) -> str:
        with self._lock:
            if self.is_loaded():
                return self.backend_active or "loaded"

            ready, detail = self.readiness()
            if not ready:
                raise MTModelNotReady(detail)

            chosen = self.resolve_backend()
            if chosen == "gguf":
                return self._load_gguf()
            if chosen == "transformers":
                return self._load_transformers()
            raise MTModelNotReady(detail)

    def _load_gguf(self) -> str:
        gguf_path = self._find_gguf_file()
        if gguf_path is None:
            raise MTModelNotReady(f"No .gguf file found in {self.gguf_dir}.")

        try:
            from llama_cpp import Llama
        except Exception as exc:
            raise MTModelNotReady(
                "llama-cpp-python could not be imported. Install a matching CUDA wheel: "
                f"'pip install -r requirements-gguf.txt'. ({exc})"
            ) from exc

        kwargs: dict[str, Any] = {
            "model_path": str(gguf_path),
            "n_gpu_layers": settings.mt_n_gpu_layers,
            "n_ctx": settings.mt_context_window,
            "n_threads": settings.resolved_cpu_threads,
            "verbose": False,
        }
        if settings.mt_flash_attn:
            kwargs["flash_attn"] = True

        try:
            try:
                model = Llama(**kwargs)
            except TypeError:
                # Older llama-cpp builds do not accept flash_attn.
                kwargs.pop("flash_attn", None)
                model = Llama(**kwargs)
        except Exception as exc:
            raise MTModelNotReady(
                f"Failed to load GGUF model '{gguf_path.name}': {exc}"
            ) from exc

        self.llama_cpp_model = model
        self.backend_active = f"gguf ({gguf_path.name})"
        logger.info("Loaded Hy-MT3 GGUF: %s", gguf_path)
        return self.backend_active

    def _load_transformers(self) -> str:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except Exception as exc:
            raise MTModelNotReady(f"Transformers backend could not be imported: {exc}") from exc

        if not torch.cuda.is_available():
            raise MTModelNotReady(
                "The Transformers NF4 backend requires a CUDA GPU. "
                "Install a CUDA PyTorch build or use the GGUF backend."
            )

        source = str(self.local_dir) if self.local_dir.exists() else self.repo_id
        compute_dtype = get_optimal_compute_dtype()

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

        try:
            tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                source,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=compute_dtype,
                trust_remote_code=True,
            )
            model.eval()
        except Exception as exc:
            raise MTModelNotReady(f"Failed to load Hy-MT3 NF4 weights from '{source}': {exc}") from exc

        self.tokenizer = tokenizer
        self.model = model
        dtype_label = "BF16" if compute_dtype == torch.bfloat16 else "FP16"
        self.backend_active = f"transformers-nf4 ({dtype_label})"
        logger.info("Loaded Hy-MT3 NF4 from %s (%s)", source, dtype_label)
        return self.backend_active

    def unload(self) -> None:
        with self._lock:
            llama_model = self.llama_cpp_model
            self.model = None
            self.tokenizer = None
            self.llama_cpp_model = None
            self.backend_active = None

            if llama_model is not None and hasattr(llama_model, "close"):
                with contextlib.suppress(Exception):
                    llama_model.close()

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("Hy-MT3 unloaded")

    # ------------------------------------------------------------- generation

    def _generation_kwargs(self) -> dict[str, Any]:
        return {
            "max_tokens": settings.mt_max_new_tokens,
            "temperature": settings.mt_temperature,
            "top_p": settings.mt_top_p,
            "top_k": settings.mt_top_k,
            "repeat_penalty": settings.mt_repetition_penalty,
        }

    def _stream_gguf(
        self,
        messages: list[dict[str, str]],
        prompt: str,
        stop_event: threading.Event | None,
    ) -> Generator[str, None, None]:
        kwargs = {
            **self._generation_kwargs(),
            "stream": True,
        }
        try:
            stream = self.llama_cpp_model.create_chat_completion(messages=messages, **kwargs)
        except Exception:
            # Some GGUF conversions ship without a chat template.
            stream = self.llama_cpp_model.create_completion(prompt=prompt, **kwargs)

        for chunk in stream:
            if stop_event is not None and stop_event.is_set():
                return
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if text is None:
                text = choice.get("text")
            if text:
                yield text

    def _stream_transformers(
        self,
        messages: list[dict[str, str]],
        stop_event: threading.Event | None,
    ) -> Generator[str, None, None]:
        import torch
        from transformers import TextIteratorStreamer

        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        if isinstance(encoded, torch.Tensor):
            inputs = {"input_ids": encoded.to(self.model.device)}
        else:
            inputs = {key: value.to(self.model.device) for key, value in encoded.items()}

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        errors: list[Exception] = []

        def run_generation() -> None:
            try:
                self.model.generate(
                    **inputs,
                    streamer=streamer,
                    max_new_tokens=settings.mt_max_new_tokens,
                    do_sample=True,
                    temperature=settings.mt_temperature,
                    top_p=settings.mt_top_p,
                    top_k=settings.mt_top_k,
                    repetition_penalty=settings.mt_repetition_penalty,
                )
            except Exception as exc:  # propagated to the consumer after the stream ends
                errors.append(exc)
            finally:
                streamer.end()

        thread = threading.Thread(target=run_generation, daemon=True)
        thread.start()
        try:
            for token in streamer:
                if stop_event is not None and stop_event.is_set():
                    break
                if token:
                    yield token
        finally:
            thread.join()

        if errors:
            raise MTExecutionError(f"Hy-MT3 generation failed: {errors[0]}")

    def translate_stream(
        self,
        source_text: str,
        target_lang: str = "English",
        stop_event: threading.Event | None = None,
    ) -> Generator[str, None, None]:
        text = source_text.strip()
        if not text:
            return

        if not self.is_loaded():
            self.load()

        prompt = build_hy_mt3_prompt(text, target_lang)
        messages = [{"role": "user", "content": prompt}]

        if self.llama_cpp_model is not None:
            with self._lock:
                yield from self._stream_gguf(messages, prompt, stop_event)
            return

        if self.model is None or self.tokenizer is None:
            raise MTExecutionError("Translation model is not loaded.")
        with self._lock:
            yield from self._stream_transformers(messages, stop_event)

    def translate(self, source_text: str, target_lang: str = "English") -> str:
        return "".join(self.translate_stream(source_text, target_lang)).strip()


mt_engine = HyMT3Engine()
