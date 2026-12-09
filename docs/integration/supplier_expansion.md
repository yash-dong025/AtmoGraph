# Reviewed supplier expansion and prediction readiness

This phase expands the source-backed SEC evidence view and checks the inputs needed for proper risk and delay prediction. It preserves the existing link model and research graph. The observations below are dated disclosures retrieved from real SEC sources, not guarantees of present shipments or calibrated risk.

## Expanded source coverage

The default watchlist now includes Apple (`320193`), Broadcom (`1730168`), TSMC (`1046179`), NVIDIA (`1045810`) and AMD (`2488`). Existing configured watchlists remain respected.

Latest-three discovery previously returned only recent 8-Ks for NVIDIA and AMD, omitting the manufacturing disclosures needed here. Discovery now supports an optional validated filing-form filter, applied before the result limit. Each monitor cycle builds a bounded three-filing pool from up to two recent general filings and one annual/quarterly filing, deduplicates it, and prioritizes an unseen structural filing. The existing three-document attempt budget and rotating issuer order remain in place. This is limited source coverage, not a complete global supplier feed.

The two reviewed source versions are:

- [NVIDIA annual filing](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm): accession `0001045810-26-000021`, filed 25 February 2026, reporting date 25 January 2026.
- [AMD quarterly filing](https://www.sec.gov/Archives/edgar/data/2488/000000248826000191/amd-20260926.htm): accession `0000002488-26-000191`, filed 4 November 2026, reporting date 26 September 2026.

Six finite assertions were reviewed with agent attribution:

| Supplier | Customer | Disclosed scope |
| --- | --- | --- |
| TSMC | NVIDIA | Wafer manufacturing |
| Samsung Electronics | NVIDIA | Wafer fabrication and memory procurement |
| Micron | NVIDIA | Memory procurement |
| SK Hynix | NVIDIA | Memory procurement |
| TSMC | AMD | Microprocessor/GPU wafers at 7 nm or smaller |
| GlobalFoundries | AMD | Primarily microprocessor/GPU wafers above 7 nm |

The filing registrant supplies explicit context for “we/our”; each observation records that customer interpretation. Exact supplier identities and dataset aliases were reviewed. Amkor/ASE claims were not inferred from generic semiconductor language. Unknown validity dates stay unknown. The existing announced Broadcom/Apple agreement remains planned and outside the ongoing projection.

## Canonical identities and research isolation

NVIDIA and AMD already exist in the full original dataset and ML node index but were absent from the bounded Neo4j display view. Their existing canonical ticker IDs and CIKs are adopted through `POST /api/v1/supplier-evidence/entities/import`, using strict `entity_id` and optional `expected_cik` fields. Arbitrary new IDs, anonymous records, guessed country values and fake risk defaults are not accepted.

Newly adopted identities carry `evidence_only=true`. The research graph export excludes these nodes before pagination. Existing research entities are checked for compatible identity and left unchanged. No research `SUPPLIES_TO` edges, features, embeddings or checkpoint files are created or changed. Original ML index membership does not establish predictive validity for current supplier contracts.

## Reproducible reviewed snapshot

[`backend/data/sec_relationship_expansion.json`](../../backend/data/sec_relationship_expansion.json) contains two source versions, seven canonical identities and six reviewed cases. It pins document/text/passage fingerprints, exact passage offsets, source/report/acceptance dates, literal search terms, company identities, scope and review basis. Full source passages, local credentials and SEC contact addresses are not committed.

Preview against stored evidence:

```bash
.venv/bin/python scripts/expand_supplier_evidence.py
```

Preview performs GET requests only. It fails clearly if required source snapshots or passages have not been stored. It does not fetch provider documents, adopt entities, create assertions or approve anything.

Explicitly apply the reviewed snapshot:

```bash
.venv/bin/python scripts/expand_supplier_evidence.py \
  --apply-reviewed \
  --reviewer 'AtmoGraph AI-assisted source review' \
  --reviewer-kind agent
```

Apply may import missing source documents and prepare missing canonical passages using literal search. All cases must then pass source, passage, identity and prior-review checks before any entity adoption, assertion or review. A mismatched source version, missing expected span, changed mapping/scope, revoked/rejected related claim or stale review stops approval. Previously approved identical cases do not acquire duplicate reviews.

This is an explicitly reviewed finite snapshot. It does not automatically approve future filings or prove that the pinned older disclosure is the provider's latest statement. Root validation separately re-fetched both actual source documents and checked their fingerprints before application. A changed source needs a new explicit review; old reviews are not silently transferred.

The separate API writes are not one transaction. Every write attempt is journaled before the request. A lost response may mean the server committed; the report marks persistence unknown, preserves earlier confirmed actions and never automatically retries the uncertain write. Reload the stored state and resolve it before retrying an approval. Preview, failure and apply reports distinguish source preparation from claim/review work.

Backend source/passage preparation uses the existing strict endpoints. `GET /api/v1/supplier-evidence/filings/{filing_id}/passages/{passage_id}` reads a stored passage belonging to that source. Filing discovery accepts optional `forms=10-K,10-Q,20-F` with existing supported forms/amendments; no arbitrary document URLs are accepted.

## Risk and delay decision

The new read-only command `.venv/bin/python ml/reports/prediction_readiness.py` audits existing labels and model-task metadata without training, loading estimator weights or producing estimates. Actual risk labels remain empty; shipment classification data does not establish verified delay days. See [prediction data readiness](prediction_data_readiness.md) for audited counts, primary-source research, leakage exclusions, authorized shipment requirements and the gate for a separate future baseline.

No current model is promoted to risk/delay prediction. No new dataset was downloaded from uncertain sources. An authorized carrier/shipper history and reviewed company outcomes remain prerequisites for proper forecasts.

## Use the application

Open [Live supplier evidence](http://localhost:3000/#evidence). The expanded evidence graph should show eight companies and seven ongoing reviewed-disclosure edges after the finite snapshot is applied, while the Network overview stays at 160 research entities and 319 research edges. The monitor continues source collection; approvals remain explicit. New checkouts need the original permitted artifacts, configured SEC contact and stored source preparation before a GET-only preview can succeed.

See the [completed validation report](supplier_expansion_validation.md) for real source checks, application/idempotence evidence, test results, browser verification and remaining limits.
