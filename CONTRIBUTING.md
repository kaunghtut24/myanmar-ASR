# Contributing

Thanks for improving Nara-Hy Studio. The project is local-first, Windows-first,
and intentionally small: FastAPI + a zero-build frontend, with each model run as
a subprocess or through a thin Python adapter.

## Development setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt -r requirements-ci.txt
```

`requirements-ci.txt` contains only the runtime surface the offline tests need.
You do **not** need models, CUDA, torch, or `llama-cpp-python` to run the suite —
every engine is mocked.

To run the real app, follow [docs/installation.md](docs/installation.md).

## Before opening a pull request

```powershell
python -m ruff check .
python -m pytest
```

Both must pass. Keep the suite offline: never add a test that downloads models
or requires a GPU. Mock engines live in `tests/conftest.py`.

## Guidelines

- Match the surrounding style; ruff enforces import order and common lint rules.
- Keep model access lazy so imports work without CUDA or optional backends.
- New HTTP behavior needs a test in `tests/`.
- User-visible changes update `CHANGELOG.md` and, when relevant, `docs/`.
- Do not commit models, generated audio, `.env`, or secrets. See `.gitignore`.
- Do not log transcripts or absolute user paths by default.
- Keep the API local-only: loopback binding, loopback CORS, size and length caps.

## Commit messages

Use a short imperative summary with an optional scope, for example:

```text
feat(tts): add per-voice speed control
fix(asr): retry ffmpeg decode once on transient failure
docs: clarify GGUF wheel install
```

## Reporting bugs

Use the issue forms under **Issues → New issue**. Include the output of
`python scripts/check_env.py`, your GPU/driver, and a minimal reproduction with
private text removed.

## Security

Please do not open public issues for vulnerabilities. See [SECURITY.md](SECURITY.md).

## License

By contributing, you agree that your contributions are licensed under the MIT
License (see [LICENSE](LICENSE)).
