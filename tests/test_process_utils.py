from __future__ import annotations

from backend.engines.process_utils import MAX_DETAIL_CHARS, summarize_process_error


def test_summarize_prefers_last_meaningful_line():
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "runner.py", line 10, in <module>\n'
        "    raise RuntimeError('model exploded')\n"
        "RuntimeError: model exploded\n"
    )

    summary = summarize_process_error(stderr, None)

    assert summary == "RuntimeError: model exploded"
    assert "Traceback" not in summary
    assert 'File "runner.py"' not in summary


def test_summarize_falls_back_when_process_is_silent():
    assert summarize_process_error(None, "   ", fallback="exited") == "exited"


def test_summarize_uses_stdout_when_stderr_is_empty():
    assert summarize_process_error("", "voice pack exploded\n") == "voice pack exploded"


def test_summarize_truncates_long_lines():
    summary = summarize_process_error("x" * (MAX_DETAIL_CHARS + 50), None)

    assert len(summary) == MAX_DETAIL_CHARS
    assert summary.endswith("…")
