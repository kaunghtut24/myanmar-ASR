# Security Policy

## Supported versions

Security fixes target the latest `0.1.x` release on the `main` branch.

## Reporting a vulnerability

Please report privately, not in a public issue. Use GitHub's
**Security → Report a vulnerability** flow, or contact the maintainers directly.
Include:

- A description of the issue and its impact.
- Steps to reproduce, with audio/text and paths removed.
- Affected version and commit.

We aim to acknowledge reports within a few days and to ship a fix or mitigation
as soon as practical.

## Threat model

Nara-Hy Studio is a **local, single-user** application. It binds to
`127.0.0.1` by default and assumes the machine and its user are trusted.

What the app does to reduce risk:

- CORS is limited to loopback origins, including any local dev port.
- Uploads are size-capped while streaming and sanitized before use, then
  deleted after transcription.
- Generated audio is name-allowlisted (`tts_<hex>.wav`) and path-contained.
- Unhandled errors return a generic message and request ID, never a traceback.
- Transcripts and absolute paths are not logged by default.
- Subprocess output is summarized; full stderr stays in the local server log.

Out of scope: multi-user hosting, exposing the server to a network, model-supply
-chain attacks, and prompt-injection through user-supplied text (the app performs
translation only, not autonomous actions).

## Secrets

Never commit API tokens or `.env` files. Models are downloaded from Hugging Face
without credentials by default. If you need a token for higher rate limits, set
`HF_TOKEN` in your environment; it is never written to the repository.

If you believe a secret was committed, revoke it immediately and open a private
report so history can be cleaned.
