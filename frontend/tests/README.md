# Frontend component interaction checks

Run `npm test` from `frontend/` after installing the lockfile dependencies. The runner uses Node's built-in test module, the existing esbuild installation, and pinned `react-test-renderer` matching React 18.3.1.

Tests bundle the actual App, API client, and NetworkGraph component. A bundle plugin substitutes only Axios's HTTP adapter; request construction, canonical stored-ID dispatch, response/error handling, and React state/handlers remain application code. Every HTTP request requires an explicit fixture. Fixtures are synthetic and no backend, model, publisher, or database is contacted.

Coverage includes hash navigation and old aliases, draft retention, stored RSS identity, explicit manual-copy behavior, partial-save retry IDs, duplicate-submit guards, inference pair association, invalid model output, partial resource failures, committed-save/failed-refresh behavior, empty/error states, RSS counters, signal navigation, and downstream calls.

Deferred transport fixtures check that a late initial health response cannot overwrite newer RSS articles. They also check that pending NLP health does not hide a ready graph or backend health, block downstream traversal, or lose a manual article draft.

Graph component checks cover one roving keyboard entry point, Arrow/Enter/Space handlers, disabled selection during an in-flight operation, dangling-edge filtering, per-instance SVG marker IDs, and delayed inference navigation with preserved pair association. These assert component state and rendered attributes, not actual browser focus or SVG layout behavior.

The renderer has no real DOM. Native form submission is represented by invoking the actual enclosing form's `onSubmit` handler. Host refs are null, so DOM-dependent graph effects do not execute. These are component interaction tests, not browser E2E tests.

Browser layout, zoom/pan/drag behavior, CSS contrast, focus behavior, mobile rendering, and the accessibility tree require separate verification. They must not be reported as passed based on this suite. Browser checks were unavailable during this test task; no browser was installed or fabricated.
