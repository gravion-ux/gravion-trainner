# Changelog

## Unreleased
- Gravion Trainner 0.3.0: added the local model store (`models --action list|verify|capacity|register`), a benchmark that measures an installed slot and ranks the next improvement methods from the measured numbers, and an experiment gate that accepts a candidate only when its score strictly improves. The store lives outside the repository: the weights, the manifests and the attribution notice are local files, and no provider, endpoint or model identifier appears in the source tree. Added `src/gravion_trainner/model_store.py` (manifest contract, integrity check, capacity report, local chat client, server runner and metrics) and `src/gravion_trainner/benchmark.py`. The graphics-memory reading comes from the operating system's own inventory of display adapters, so no device tool is needed and no vendor is named; an operator who knows a more exact number can state it in `GRAVION_VRAM_TOTAL_BYTES`. Added `docs/MODEL-STORE.md` and the `Weights` workflow, which installs and verifies a configured weight bundle on a GitHub runner so the weights never have to sit on a laptop. The package version, the `VERSION` file, the manifest, the README heading and the HTTP user agent now all read 0.3.0.
- Gravion Trainner: added a fixed-holdout lane — `stratified_holdout_split` builds a deterministic (seed-keyed, input-order independent), intent-stratified train/holdout split, keeps singleton intents in training and names them, and moves holdout cases that exactly or nearly duplicate training cases back into training so the holdout stays leakage-clean; `check_split_leakage` reports exact/near-duplicate pairs across any split. Added checkpoint selection with rollback — `select_checkpoint` judges a whole checkpoint history on fixed-holdout scores (only test-passing checkpoints eligible, earliest wins ties, tolerance avoids deployment churn) and decides promote/keep/rollback, naming a test-failing deployment instead of silently keeping it. Both are exported in the public API and available as the `split` and `checkpoint` CLI commands. The local Gravion responder now rejects out-of-range/NaN thresholds and non-string fallbacks before any prediction, treats a whitespace-only prediction as no answer, wraps prediction failures in `GravionLocalError`, and rejects duplicate keys in weights JSON instead of silently dropping part of the stored model; the responder helpers are exported from the package root.
- Gravion Trainner: name a combining tilde as a tilde impostor in endpoint hostnames and paths — U+0303 after a composable letter was named as a decomposed spelling because the decomposed check ran before the tilde check there; the tilde check now runs first in both, while a genuinely decomposed spelling is still named as decomposed. Structured .npy descr field names now reject the same eleven impostor families (pipe, tilde, caret, hash, ampersand, question, exclamation, plus, cross, division, grave) the archive entry names already reject; a plain field name still counts. The docs now call `python3` instead of bare `python` for every install, test and CLI command, so a copied command runs on systems without a `python` alias.
- Gravion Trainner: reject pipe, tilde, caret, hash, ampersand, question, exclamation, plus, cross, division and grave impostors in the evaluator's own identity validators — dataset ids and intents, case fingerprint and dedupe, endpoint-client and evaluate-guard model names — which previously accepted all eleven families. The dental click and modifier-letter vertical lines are now named as pipe impostors (not Latin Extended-B or spacing modifiers), the turned ampersand as an ampersand impostor (not a letterlike symbol), and the combining tilde as a tilde impostor (not a decomposed spelling); a plain ASCII pipe stays valid. `scripts/test-all.sh` now calls `python3` instead of bare `python`, so the gate runs on systems without a `python` alias.
- Gravion Trainner: reject dash impersonators in the endpoint URL — a dash-shaped character in the base URL hostname or path now fails before any request is sent, so the API key cannot travel to a lookalike host (a hyphen lookalike encodes to a different DNS name) or a different path; a plain hyphen-minus stays valid. Small-form dashes U+FE58/U+FE63 are now rejected with the dash reason everywhere instead of the small-form-variant reason, and the compact report now rejects dash impostors in per_intent, weakest_intents, weakest_route and by_route names, which previously accepted them.
- November 2026 audit pass: the package now exports its public API (`EvalCase`, `OpenAICompatibleClient`, `evaluate`, `load_dataset`, `score_output`) with a sorted `__all__` and a `__version__`, and `cli.main(argv)` accepts an argument list so the command can be tested as a function. Added `tests/test_public_api.py`. `docs/TEST-RESULTS.md` now records the verified suite counts (153 tests, 152 passed, 1 skipped) and marks the earlier 82/82 figure as superseded. Added `docs/REMEDIATION-2026-11-PASS2.md`. The `LICENSE` file now carries the complete MIT text, including the warranty and liability clauses that were missing. The prose uses one spelling convention: American English.
- Gravion Trainner: fixed a Windows-only defect in the **test harness** where the local mock HTTP server did not drain the POST request body, so Windows reset the socket and the client observed `ConnectionAbortedError` instead of the real response. The product code and the redirect-blocking behaviour are unchanged; the suite now passes 30 consecutive runs where 12 previously produced 4 failures.
- Added `https://github.com/gravion-ux/agent-browser/tree/mainpackage-lock.json`. The JavaScript dependency graph is now fully locked, `npm audit --audit-level=high` reports 0 vulnerabilities, and CI installs from the lockfile with `npm ci` for reproducible builds.
- Added `scripts/scan-secrets.py`, a self-contained credential and secret-file scanner that fails the build on committed API keys, tokens, private keys, `.env` files, tunnel credentials or WireGuard profiles. Wired into CI as the `secret-scan` job.
- Added `scripts/syntax-checks.py`, an offline static gate covering JavaScript syntax, Python compilation, JSON/JSONL/TOML/YAML parsing, shell syntax and CLI smoke entry points. Wired into CI as the `syntax-checks` job.
- CI: renamed the workflow to `CI`, added concurrency cancellation for superseded runs, per-job timeouts, least-privilege `permissions: contents: read` and `fail-fast: false` matrix strategies.
- Added `docs/PUBLICATION-VERIFICATION.md`, an independent dated verification record covering every suite result, the Windows defect and its root cause, the lockfile and advisory audit, the credential scan and the items that remain unverifiable. The original 0.4.3 audit and test records are preserved unchanged.
- Added `.gitattributes` forcing LF for text files, so `scripts/test-all.sh` keeps working on Linux and macOS runners and on Windows checkouts with `core.autocrlf=true`.

## 0.4.3 — deeper validation and release audit
- Privacyflow: validate WireGuard interface ListenPort/FwMark/MTU/Table/SaveConfig, allow valid DNS search domains, reject malformed numeric DNS, unknown directives, executable wg-quick hooks and oversized profile/config files.
- Privacyflow: CLI now clearly states that the configured kill-switch requirement is not a live firewall control in this dry-run release.
- Added regression coverage for all additional parser and safety cases; full suite now passes 82/82, including injected DNS-answer regression tests.
- Verified both Node packages with `npm pack --dry-run` and built wheels + editable installs for both Python packages.
- Added explicit limitations for unavailable Playwright/Chromium, npm audit, live Cloudflare, WireGuard route/leak tests and Docker/Caddy checks.

## 0.4.2 — deep audit and hardening
- Localshare: fixed IPv6 origin formatting, decimal port validation, cross-platform cloudflared detection and named-config regular-file checks; added wildcard email-domain access and fake-cloudflared process integration test.
- Agent Browser: canonicalized hostname allow-lists, blocked non-public network destinations by default, added explicit private-network opt-in, blocked service workers from bypassing Playwright request routing, and fixed cross-platform CLI entrypoint detection.
- Privacyflow: strengthened WireGuard key, endpoint, address, AllowedIPs, DNS and TOML type validation; rejected duplicate profile paths and added valid multi-peer config parsing.
- Gravion Trainner: rejected empty/duplicate expected phrases and empty runs, restricted cleartext HTTP to loopback endpoints, disabled redirects to protect API credentials, bounded response/dataset sizes, and added local HTTP + CLI end-to-end tests.
- Demo web: added HTML escaping, security headers, basic configuration validation, graceful shutdown and container healthcheck.
- CI: added demo tests, Playwright/Chromium runtime smoke testing, Compose/Caddy validation and a demo-container build job.


## 0.4.1 — 2026-11-04
- Fixed Privacyflow accepting TOML booleans as integer rotation intervals.
- Hardened Gravion Trainner dataset loading against missing files, non-object JSONL rows, empty identifiers/prompts and duplicate case IDs.
- Fixed case-insensitive missing-keyword reporting when expected terms differ only by capitalization.
- Validated model endpoint URLs and timeout bounds before network requests.
- Added support for text-part arrays in compatible chat-completions responses.
- Expanded regression coverage from 29 to 35 tests and removed generated Python bytecode from the release archive.

## 0.4.0 — 2026-11-04
- Confirmed the four product names: Localshare, Privacyflow, Agent Browser and Gravion Trainner.
- Consolidated the repository, product portfolio and documentation around these four independent projects.
- Added Agent Browser challenge detection and terminal-mediated human handoff.
- Added a dedicated Gravion Trainner architecture and measured evaluation pipeline document.
- Updated the test runner and CI matrix to cover exactly the four projects.
- Added a 29-test results record and current protected Quick Tunnel reference.

## 0.3.0 — 2026-11-04
- Expanded the product documentation, architecture guidance and development workflow.

## 0.2.0 — 2026-11-04
- Expanded Localshare from Quick Tunnel-only to Quick + configured Named Tunnel modes.
- Added local, named tunnel and direct VPS deployment documentation and a Caddy Compose demo.
- Added initial runnable Privacyflow, Agent Browser and Gravion Trainner utility starters with unit tests.

## 0.1.0 — initial foundation
- Initial product specifications and Localshare temporary tunnel CLI.
