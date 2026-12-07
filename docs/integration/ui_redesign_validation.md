# AtmoGraph workspace redesign — 4 December 2026

> Historical 4 December results. See [the final 7 December validation](project_completion_validation.md) for subsequent browser, installation and security verification.
## Result

The existing React dashboard has been redesigned as a light, focused workspace. The implementation and automated checks are complete. Independent functional and security reviews found and verified repairs for stale resource loading and contrast problems. Overall visual acceptance remains **BLOCKED** because browser access is unavailable; no pixel-perfect, mobile-browser, accessibility, or bug-free claim is made.

The checkout remains on `integration`. Existing uncommitted backend/NLP work was preserved. This task did not modify the backend, NLP implementation, ML model, checkpoint, or datasets. No commit, push, merge, or deployment was performed.

## User-visible changes

- A light sidebar, restrained purple accents, readable secondary text, consistent spacing, clearer card hierarchy, and branded browser metadata/favicon replace the previous mixed dark/light screen.
- Three hash-based views separate **Network overview**, **News & signals**, and **Link explorer**. Old `#overview` and `#inference` links still work. Drafts and results remain in root state while navigating.
- The relationship map has fit/zoom buttons, a clear legend, selected-company highlighting, filtered dangling edges, unique SVG IDs, and keyboard node selection. Normal wheel scrolling passes through; Ctrl/⌘ + scroll zooms. Touch users scroll the page and use zoom buttons.
- Company search, incoming/outgoing link counts, downstream paths, and recent signals sit beside the map rather than competing with a long article/inference form.
- News has a searchable reading list and a stored original preview. **Edit as manual copy** explicitly clears the canonical ID and original URL; the original remains unchanged. Manual input, stored RSS origin, extracted mentions, company matches, and unverified signals stay distinct.
- Link inference displays the exact company pair with its score. Invalid IDs, non-finite scores, or scores outside the contract produce an error. Results are never labeled as risk or delay forecasts.
- Initial resources publish independently. A slow NLP request does not hide a ready graph or block graph traversal. Article request versions prevent an older response from replacing a newer RSS list.
- A synchronous action guard prevents duplicate writes. Mutators are disabled during inference/analysis. Confirmed NLP persistence retains a canonical retry ID; a committed analysis remains visible if follow-up refresh fails.
- Responsive CSS moves navigation to a labeled bottom bar on smaller screens. Reduced-motion preferences, focus styles, labels, live status, and a skip link are implemented. Their actual browser behavior still requires validation.

## Files changed in this task

- `frontend/src/App.tsx`
- `frontend/src/styles.css`
- `frontend/src/components/NetworkGraph.tsx`
- `frontend/src/components/NetworkGraph.css` (new)
- `frontend/index.html`
- `frontend/public/favicon.svg` (new)
- `frontend/package.json`, `frontend/package-lock.json` (new lockfile)
- `frontend/eslint.config.js` (new)
- `frontend/tests/component-harness.mjs`, `app.test.mjs`, `graph.test.mjs`, `README.md` (new)
- `frontend/README.md`
- This validation report

The earlier API-client and response-type changes remain preserved; no endpoint contract was changed by the redesign.

## Actual validation

From `frontend/`:

```bash
npm test
npm run lint
npm run build
npm audit --json
```

From the repository root:

```bash
RUN_LIVE_STACK=1 .venv/bin/python -m pytest -p no:cacheprovider tests/test_live_stack.py
.venv/bin/python -m ml.inference.artifacts verify
git diff --check
```

| Check | Observed result |
|---|---|
| Component interaction suite | **29 passed**, no failures/skips, 739.61 ms, exit 0 |
| ESLint, TypeScript and React Hooks rules | Passed, no errors/warnings, exit 0 |
| TypeScript + Vite production build | Passed, 1558 modules, exit 0 |
| npm dependency audit, including development dependencies | **0 vulnerabilities**, exit 0 |
| Real HTTP/spaCy/Neo4j/GraphSAGE integration regression | **2 passed**, 1.22 seconds, exit 0 |
| Existing ML artifact manifest | **21 files verified**, recorded training fingerprints matched |
| Whitespace check | Exit 0 |
| Local HTTP delivery | `/`, favicon, current App/styles, graph proxy and NLP health proxy returned 200 |

Final production output: CSS 33.16 kB (gzip 7.81 kB), JavaScript 320.80 kB (gzip 104.73 kB). The local frontend was restarted with the patched Vite version and remains at `http://localhost:3000`.

The previous backend/NLP task's 397-test result remains recorded separately; those full suites were not rerun or counted again for this UI-only task.

## Test boundaries

Component tests execute the actual App, API client, and graph component with only HTTP transport mocked. They cover navigation/aliases, draft retention, stored-ID requests without bodies, manual copies, canonical retries, same-turn duplicate submission, pair-bound scores, invalid outputs, partial failures, retained committed results, RSS counters, independent resource loading, stale article responses, downstream actions, graph keyboard handlers, dangling edges, independent SVG IDs, and delayed inference during navigation.

The renderer has no real DOM. SVG refs are null, so browser-dependent D3/ResizeObserver effects do not execute. Tests invoke actual React handlers; they do not prove layout, native form validation, real focus, pointer gestures, browser history, or accessibility-tree behavior. Fixtures are explicitly synthetic. The two separate live tests use actual HTTP services and the preserved model, with clearly distinguished synthetic and real stored RSS inputs.

Independent review reproduced the old stale-resource behavior and confirmed its repair. Static sRGB calculations verified the reported text contrast fixes, and meaningful node/edge colors now meet the reviewed 3:1 non-text target. These calculations are not a complete rendered-page accessibility audit.

## Tooling and dependency changes

Pinned `react-test-renderer` 18.3.1 matches the existing React version. The previously broken lint command now has a local flat configuration with pinned ESLint 10.16.0, `@eslint/js` 10.0.1, typescript-eslint 8.74.0, and React Hooks plugin 7.1.1. Validation used Node 26.7.0.

The initial dependency audit found vulnerable Vite/esbuild tooling. Vite was patched to 6.4.6, updating esbuild to 0.25.12; existing plugin compatibility was checked. This addresses the relevant [Vite file-serving advisory](https://github.com/vitejs/vite/security/advisories/GHSA-rq7h-c2jc-7f22) and [esbuild development-server advisory](https://github.com/evanw/esbuild/security/advisories/GHSA-67mh-4wv8-2f99). An intermediate Vite 6.4.4 audit still reported a query-bypass issue, so 6.4.6 was installed before final checks. No `npm audit fix --force`, permission bypass, or production dependency upgrade was used. A clean audit reports known advisories at the time of the scan, not proof of complete security.

## Remaining browser acceptance

Native browser inventory reported `Local browser access is unavailable for this chat`; the native Chrome fallback returned `Invalid app: Google Chrome`. No browser screenshot or interaction success is claimed.

Before treating visual acceptance as complete, verify in a browser-enabled session:

1. Desktop and narrow layouts (for example 1440 px, 768 px and 390 px), text wrapping, overflow, and the mobile navigation bar.
2. Keyboard focus, skip link, hash back/forward navigation, and selected-company search.
3. Graph fit, zoom, pan, normal page scrolling, touch scrolling, and focus visibility.
4. Real stored RSS selection/analysis, manual copy, conflict messages, and a graph-save retry after confirmed NLP persistence.
5. Busy controls, long headlines/evidence, empty data, and service outages.

Open `http://localhost:3000/#network`, `/#news`, or `/#links`. Refresh an already-open tab to load the redesign. Installation uses `npm ci` from `frontend/`; full-stack startup remains `.venv/bin/python scripts/run_local.py` from the repository root when services are not already running.
