# Running the integrated AtmoGraph research demo

This follow-up connects the existing React, FastAPI, Neo4j, NLP, and ML modules locally. It preserves the original model weights and research IDs. It does not provide validated company disruption-risk or delivery-delay forecasts.

## Start

From the repository root, using the existing virtual environment:

```bash
.venv/bin/python scripts/run_local.py
```

Open **http://localhost:3000**. Backend API documentation is at **http://127.0.0.1:8010/docs**. Leave the launcher running. Ctrl+C stops only processes launched by that invocation. Existing services on other ports are not changed. If a required port is occupied, the launcher exits rather than killing another process.

The launcher provisions an isolated Neo4j Community 5.26.34 database under ignored `.runtime/`, checks the official archive SHA-256 before extraction, generates local credentials with file permissions `0600`, imports a connected research view, and starts the existing NLP, backend, and React applications. No Docker daemon, paid account, or teammate credential is needed for this local setup. Java 21 and Python 3.12+ are required; validation used Python 3.13. Node.js 20.19+ (20.x), 22.13+ (22.x), or 24+ and npm are also required. POSIX storage currently supports macOS/Linux.

The pinned database release and installation approach follow the [official Neo4j release notes](https://neo4j.com/release-notes/) and [installation documentation](https://neo4j.com/docs/operations-manual/5/installation/). No third-party database binary is used. All services bind to the local machine; this is not a public deployment.

| Service | Local address |
|---|---|
| React / Vite | `http://localhost:3000` |
| FastAPI backend | `http://127.0.0.1:8010` |
| Existing NLP service | `http://127.0.0.1:8011` |
| Isolated Neo4j HTTP | `http://127.0.0.1:17474` |
| Isolated Neo4j Bolt | `bolt://127.0.0.1:17687` |

Logs are `.runtime/{neo4j,nlp,backend,frontend}.log`. NLP article/annotation stores are isolated under `.runtime/nlp/`; existing module data files are not overwritten. Neo4j data and credentials persist across restarts. Do not commit or distribute `.runtime/`.

## Fresh checkout prerequisites

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt -r ml/requirements-test.txt -r atmograph-nlp/requirements.txt -r ml/requirements-inference-tested.txt
.venv/bin/python -m spacy download en_core_web_sm
```

Obtain the original permitted graph datasets and existing trusted checkpoint at `ml/experiments/graphsage_link_prediction/checkpoint.pt`. The files required for inference are listed in the [ML/backend API contract](../api/api_contract.md#43-backend-inference-adapter). The launcher does not retrain or manufacture model artifacts. Run `.venv/bin/python scripts/run_local.py --check` to validate versions, imports and artifact integrity before startup. First startup needs internet for the official Neo4j download and, if absent, lockfile-based frontend dependency installation. Later startup reuses local artifacts; live RSS ingestion still needs internet.

Existing dataset license notices remain authoritative. The importer reads a bounded named SAMPOQ subset from the existing processed data. It does not import restricted disruption datasets or attach named companies to anonymous research IDs. No license terms are changed.

## Demo flow

1. Confirm Neo4j is connected and NLP is ready.
2. Select a company in the network or entity list. Trace downstream to show reachable entities and paths up to three hops away. Reachability is not a predicted effect or risk probability.
3. Fetch live RSS, then select a stored article. Alternatively paste real article text and its source. Editing a fetched article marks it as manually submitted.
4. Analyze and save. The existing spaCy/rule extractor returns mentions. Unique exact names or explicit dataset aliases map to existing graph IDs. Ambiguous/fuzzy matches remain suggestions; unmatched names receive no invented ID.
5. Review stored news signals. A small keyword rule detects fire, flood, strike, earthquake, port closure, and certain transport-delay phrases. Every result remains `unverified` and includes evidence and source provenance. A mentioned company is not asserted to be affected. No keyword means no disruption signal is created.
6. Choose two companies and run link inference. The real preserved GraphSAGE checkpoint returns an experimental, uncalibrated model score. The current dot-product decoder is symmetric. A score is never converted to company risk, a severity label, or delay days.

The imported view has **160 named SAMPOQ entities and 319 observed directed relationships**, centered on Apple. It is a connected subset for a usable local demo, not the entire research graph. All IDs are unchanged, so these entities are already present in ML inference. The model still uses its full original graph context.

## Storage and API additions

`POST /api/v1/news/analyze` accepts `title`, `description`, `source`, `url`, `source_type` (`manual` or `mock`), and optional `published_at`. It calls the existing NLP service's `POST /api/nlp/analyze`, persists the article and annotation there, and stores provenance and exact graph matches in Neo4j.

Analyze a fetched RSS article using bodyless `POST /api/v1/news/analyze/{article_id}`. The canonical article comes from NLP storage. Raw submissions cannot claim RSS provenance. Editing a selected article clears its stored ID and changes origin to manual. Same-content duplicates preserve stored provenance; changed-content URL/ID reuse and cross-origin duplicates return `409`. See [identity, transaction, and retry rules](news_consistency.md).

New Neo4j records:

```text
(:NewsSignal)-[:FROM_ARTICLE]->(:NewsArticle)
(:NewsSignal)-[:MENTIONS]->(:Entity)
```

`NewsSignal` contains keyword kind, text evidence, detection method, and unverified status. It has no risk, severity, or delay value. Canonical identity resolution and uniqueness constraints make repeated submissions idempotent. One managed Neo4j transaction reconciles the complete analysis snapshot, including removal of stale signals and mentions. These records are separate from the original disruption/risk storage APIs, which remain available unchanged.

Other backend endpoints: `GET /api/v1/news`, `POST /api/v1/news/ingest`, `GET /api/v1/news/signals`, and `GET /api/v1/news/health`. Browser requests use Vite's same-origin proxy. Set `ATMOGRAPH_BACKEND_URL` when running Vite against a different backend; `VITE_API_BASE_URL` can override the browser API origin.

NLP/Neo4j outages return clear `503` errors. Malformed NLP output returns `502`; request validation returns `422`. ML inference retains its documented `404`, `422`, `502`, and `503` behavior. No failure returns an invented score.

## Validation

With the launcher running, from the repository root:

```bash
RUN_REAL_ML_SMOKE=1 RUN_LIVE_STACK=1 RUN_NEWS_CONSISTENCY_LIVE=1 .venv/bin/python -m pytest -p no:cacheprovider ml/tests backend/tests tests
PYTHONPATH=atmograph-nlp .venv/bin/python -m pytest -c atmograph-nlp/pytest.ini -p no:cacheprovider atmograph-nlp/tests
cd frontend
npm run build
```

`tests/test_live_stack.py` uses live HTTP services, the real spaCy model, the real Neo4j driver/database, and the preserved GraphSAGE checkpoint without mocks. One input is explicitly marked synthetic to make fire detection reproducible; a separate test analyzes an actual RSS article and verifies persisted provenance. The tests distinguish real module execution from real news claims.

Observed real-news example: a fetched article about Ford and Revolution Space produced four extracted mentions, matched the exact Ford research ID, and persisted in Neo4j. It had no configured disruption keyword; no disruption was fabricated. A separate synthetic Apple/fire scenario verified signal links, repeated-submission behavior, downstream paths, and actual model inference.

Browser checks exercise the React network, downstream action, model inference, RSS fetch, and article submission. See the follow-up validation report for final counts and responsive/browser checks.

## Limits

- This is a locally integrated research demo, not a production deployment.
- Keyword signals have no measured classifier accuracy or negation handling and require review. Fuzzy suggestions are never automatically accepted.
- Named-entity recognition and matching can miss companies or report ambiguity. The displayed research view is bounded; a real news entity may not be present.
- Dataset relationships describe observations, not necessarily current live supplier contracts.
- The GNN remains uncalibrated, feature-limited, and symmetric at its decoder. No validated risk/delay model was added.
- No authentication, deployment, team approval, Git commit, or Git push is performed by this integration.

The isolated launcher serves the manifest-verified default checkpoint and uses same-origin requests to its local backend. Unset a nondefault `ML_LINK_CHECKPOINT` before using it. Custom checkpoints or external browser API origins belong to the separately configured developer startup path. The launcher validates the configured spaCy model and binds the serving checkpoint to the verified absolute path.
