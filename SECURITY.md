# Security & Repository Hygiene Audit

This repository has been audited to ensure **zero secrets, zero backdoors, zero local machine leakage, and minimal dependency attack surface**.

## Safeguards Implemented

1. **Zero Hardcoded Credentials or Local User Paths**
   - All pipeline scripts under `src/pipeline/` resolve paths dynamically via `os.environ.get("JDF_ROOT", ...)` relative to the repository root rather than embedding local Windows user directories or network paths.
   - No API keys, tokens, `.env` files, or private certificates are committed (enforced via `.gitignore`).

2. **Web Dashboard Hardening (`src/dashboard/serve_dashboard.py` & `index.html`)**
   - **Localhost-Only Binding:** Defaults strictly to `127.0.0.1:8085` (not exposed on `0.0.0.0` public interfaces).
   - **Threaded Non-Blocking Server:** Uses Python standard library `ThreadingHTTPServer`—zero third-party web server dependencies.
   - **Path Traversal Protection:** `/api/<endpoint>` requests are validated against an explicit `ALLOWED_ENDPOINTS` allowlist; static file serving is restricted strictly to `ALLOWED_STATIC_PATHS`.
   - **Security Headers:** Sets `X-Content-Type-Options: nosniff` and `X-Frame-Options: SAMEORIGIN`.
   - **DOM XSS Sanitization:** Embedded Markdown previews escape `&`, `<`, and `>` characters prior to formatting.

3. **Artifact Exclusion (`.gitignore`)**
   - Large multi-gigabyte raw PDF archives (`*.zip`), pickled binary model artifacts (`*.joblib`, `*.pkl`), temporary logs, and IDE configs are excluded so the repository remains clean, inspectable, and lightweight.
