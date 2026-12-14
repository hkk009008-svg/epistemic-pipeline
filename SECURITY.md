# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 3.x     | Yes                |
| < 3.0   | No                 |

## Reporting a Vulnerability

If you discover a security vulnerability, **do not open a public issue**. Instead:

1. **Private Report:** Submit a detailed report via GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability) feature on this repository.
2. **Include:** A description of the vulnerability, steps to reproduce, affected endpoints/modules, and (if possible) a suggested fix.
3. **Response time:** We aim to acknowledge reports within 48 hours and provide a fix or mitigation within 7 days for critical issues.

## Security Design

### Authentication & Control-Plane Isolation
- **Admin configuration endpoints** (`POST /api/openai/config`, `/api/tavily/config`, `/api/tavily/toggle`, `/api/stage/config`, `/v2/admin/config`) require `Authorization: Bearer <ADMIN_TOKEN>` (timing-safe `hmac.compare_digest`) when `ADMIN_TOKEN` is set.
- **Fail-closed default**: With neither `ADMIN_TOKEN` nor `KNOWLEDGE_API_TOKEN` set, those endpoints return HTTP `403` unless the request comes directly from the machine running the service: loopback socket peer, `localhost`/loopback `Host` and `Origin`, and no forwarding header (`X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `Via`, ...). `X-Forwarded-For` is never used to grant access. A reverse proxy or tunnel on the same machine that adds no forwarding header cannot be told apart from a local caller, so set `ADMIN_TOKEN` whenever one is in front.
- **Shared control-plane lock-down**: When `KNOWLEDGE_API_TOKEN` is set and `ADMIN_TOKEN` is unset, `KNOWLEDGE_API_TOKEN` automatically protects all model/provider config endpoints so an unauthenticated caller cannot redirect private grounded evidence packets to an attacker-controlled endpoint.
- **Grounded corpus endpoints** (`POST /api/grounded/documents/{document_id}`, `GET /api/grounded/documents`, `POST /api/grounded/sync-folder`, `POST /api/grounded/query`, `GET /api/grounded/receipts/{run_id}`) fail closed with HTTP `503` until `KNOWLEDGE_API_TOKEN` is configured, and require `Authorization: Bearer <KNOWLEDGE_API_TOKEN>` on every request.

### Input Validation, Prompt-Injection & SSRF Defenses
- All API inputs are validated through Pydantic v2 models (`MAX_PROMPT_LENGTH = 10,000` characters; grounded queries bounded by NFKC-normalized byte ceilings before retrieval).
- System prompt overrides (`gpt1_system`, `gpt2_system`, `gpt3_system`) are stripped unless `ALLOW_PROMPT_OVERRIDE=true` (development only).
- **Pre-flight prompt-injection shield (`pipeline/shield/injection.py`, `normalization.py`)**: Scans prompts and generated drafts for combinatorial directive overrides, XML/delimiter breakouts, polyglot JSON codeblocks, recursive Base64 wrappers, ANSI/zero-width obfuscation, and Cyrillic/Greek homoglyphs; external search snippets are isolated inside `<untrusted_evidence>` boundaries.
- **SSRF protection (`api/routes.py`)**: Custom stage `base_url` values are parsed with `urlparse` (preventing `user:pass@attacker.com` authority bypasses), checked against `_ALLOWED_HOSTS` (extendable via `ALLOWED_BASE_URLS`), disallow subdomain matching on `localhost`/`127.0.0.1` (DNS-rebinding defense), and require `https://` for non-local hosts.
- **Path-traversal & symlink containment (`pipeline/knowledge_store.py`, `pipeline/grounded_evaluation.py`)**: Document IDs, logical folders, and evaluation outputs enforce strict subpath and non-symlink checks under `KNOWLEDGE_ROOT`. `POST /api/grounded/sync-folder` is disabled (HTTP `503`) until `KNOWLEDGE_INGEST_ROOT` is set; the resolved real path of the requested folder and of every file in it must be inside that root, so `..` traversal and symlink escapes are refused.

### Output & UI Safety
- Raw unhandled exception messages are never exposed to clients — both the global FastAPI exception handler and NDJSON streaming generators log exceptions server-side and return generic `"Internal server error"` payloads.
- API keys are redacted in all `GET` config responses (returning short previews only) and excluded from grounded run receipts.
- Web UI (`api/ui.py`) HTML-escapes dynamic claim/source text and restricts rendered external source `<a href>` links to `http://` and `https://` schemes.

### Transport Security & Rate Limiting
- CORS is disabled by default (same-origin only); configurable via `ALLOWED_ORIGINS`.
- Security headers are set on all responses: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection: 1; mode=block`, `Referrer-Policy: strict-origin-when-cross-origin`.
- HSTS (`Strict-Transport-Security`) is enabled when `FORCE_HTTPS=true`.
- Per-IP sliding-window rate limiter (`RATE_LIMIT_PER_MINUTE`, default `20` req/min) protects pipeline, grounded, and stress endpoints. It keys on the socket peer address; `X-Forwarded-For` is used only when `TRUSTED_PROXY_DEPTH` is set to the number of trusted proxies (then the entry that many places from the right, which the proxy appended, is used).
- `POST /api/stress` (up to 100 pipelines per call) requires the same operator access as the admin configuration endpoints and refuses request bodies over 4 KB with HTTP `413`.

### Supply Chain & Static Analysis
- Dependabot is configured for weekly `pip` and `github-actions` updates.
- CodeQL security analysis and OpenSSF Scorecard run automatically in GitHub Actions.

## Hardening Checklist for Production

- [ ] Set `ADMIN_TOKEN` to a strong random secret (and a separate `KNOWLEDGE_API_TOKEN` if grounded RAG is enabled)
- [ ] Mount `KNOWLEDGE_ROOT` on an encrypted, persistent private volume (never commit `knowledge_data/`)
- [ ] Set `FORCE_HTTPS=true`
- [ ] Set `ALLOWED_ORIGINS` to your exact frontend origin(s)
- [ ] Review `ALLOWED_BASE_URLS` if using custom OpenAI-compatible endpoints
- [ ] Ensure `ALLOW_PROMPT_OVERRIDE` is unset or `false`
- [ ] Run behind a trusted reverse proxy (Railway, nginx, Cloudflare) for TLS termination
- [ ] Set `TRUSTED_PROXY_DEPTH` to the number of proxies in front of the service (Railway: `1`)
