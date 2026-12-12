from __future__ import annotations

import pytest
from backend.app import _sse
from backend.engines import mt_engine as mt_module
from backend.engines.mt_engine import (
    HyMT3Engine,
    build_hy_mt3_prompt,
)

SOURCE = "မင်္ဂလာပါ ကမ္ဘာ"
PROMPT = (
    "Translate the following text into English. "
    "Note that you should only output the translated result without any additional "
    f"explanation:\n\n{SOURCE}"
)


def test_prompt_matches_official_format():
    assert build_hy_mt3_prompt(SOURCE) == PROMPT


def test_prompt_honors_custom_target_language():
    prompt = build_hy_mt3_prompt(SOURCE, "Burmese")
    assert prompt.startswith("Translate the following text into Burmese.")
    assert prompt.endswith(SOURCE)


def test_sse_keeps_burmese_unescaped():
    line = _sse({"token": SOURCE})

    assert line.startswith("data: ")
    assert line.endswith("\n\n")
    assert SOURCE in line
    assert "\\u" not in line


def make_engine(tmp_path, backend: str = "auto") -> HyMT3Engine:
    return HyMT3Engine(
        backend=backend,
        gguf_dir=tmp_path / "gguf",
        local_dir=tmp_path / "local",
    )


def add_gguf(engine: HyMT3Engine) -> None:
    engine.gguf_dir.mkdir(parents=True, exist_ok=True)
    (engine.gguf_dir / "Hy-MT3-7B-Q4_K_M.gguf").write_bytes(b"GGUF")


@pytest.fixture
def modules(monkeypatch):
    available: set[str] = set()

    def fake_available(name: str) -> bool:
        return name in available

    monkeypatch.setattr(mt_module, "_module_available", fake_available)
    return available


def test_resolve_auto_prefers_gguf(tmp_path, modules):
    engine = make_engine(tmp_path)
    add_gguf(engine)
    modules.update({"llama_cpp", "torch", "transformers", "bitsandbytes", "accelerate"})

    assert engine.resolve_backend() == "gguf"


def test_resolve_auto_falls_back_to_transformers(tmp_path, modules):
    engine = make_engine(tmp_path)
    modules.update({"torch", "transformers", "bitsandbytes", "accelerate"})

    assert engine.resolve_backend() == "transformers"


def test_resolve_auto_reports_unavailable(tmp_path, modules):
    engine = make_engine(tmp_path)

    assert engine.resolve_backend() == "unavailable"
    ready, detail = engine.readiness()
    assert not ready
    assert "llama-cpp-python" in detail
    assert "CUDA PyTorch" in detail


def test_explicit_gguf_requires_llama_cpp(tmp_path, modules):
    engine = make_engine(tmp_path, backend="gguf")
    add_gguf(engine)

    assert engine.resolve_backend() == "unavailable"
    modules.add("llama_cpp")
    assert engine.resolve_backend() == "gguf"


def test_explicit_transformers_requires_full_stack(tmp_path, modules):
    engine = make_engine(tmp_path, backend="transformers")
    modules.update({"torch", "transformers"})

    assert engine.resolve_backend() == "unavailable"
    modules.update({"bitsandbytes", "accelerate"})
    assert engine.resolve_backend() == "transformers"


def test_gguf_prefers_q4_k_m_over_other_quants(tmp_path):
    engine = make_engine(tmp_path)
    engine.gguf_dir.mkdir(parents=True)
    for name in ("Hy-MT3-7B-Q8_0.gguf", "Hy-MT3-7B-Q4_K_M.gguf", "Hy-MT3-7B-Q6_K.gguf"):
        (engine.gguf_dir / name).write_bytes(b"GGUF")

    assert engine._find_gguf_file().name == "Hy-MT3-7B-Q4_K_M.gguf"


def test_readiness_reports_loaded_backend(tmp_path):
    engine = make_engine(tmp_path)
    engine.model = object()
    engine.backend_active = "gguf (fake.gguf)"

    assert engine.readiness() == (True, "gguf (fake.gguf)")
    assert engine.info()["resolved"] == "gguf (fake.gguf)"


def test_unload_is_idempotent(tmp_path, modules):
    engine = make_engine(tmp_path)

    engine.unload()
    engine.unload()

    assert not engine.is_loaded()
    assert engine.backend_active is None
