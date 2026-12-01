# Member 1 Neo4j graph schema

## Nodes
- `:Entity` with unique `id`, `name`, `kind`, `city`, `country`, `risk_score`.
- `kind` is `SUPPLIER`, `MANUFACTURER`, `PORT`, `WAREHOUSE`, or `RETAILER`.
- `:Disruption` has unique `id`, `kind`, `severity`, `description`, `observed_at`, `risk_score`.
- `:Prediction` has unique `id`, `horizon_days`, `predicted_delay_days`, `risk_score`, `model_name`, `generated_at`.

## Relationships
- `(:Entity)-[:SUPPLIES_TO]->(:Entity)`
- `(:Entity)-[:SHIPS_TO]->(:Entity)`
- `(:Entity)-[:DISTRIBUTES_TO]->(:Entity)`
- `(:Disruption)-[:AFFECTS]->(:Entity)`
- `(:Prediction)-[:PREDICTS_FOR]->(:Entity)`

Transport/business edges have numeric `transit_days`. Edges point **upstream to downstream**.

## Design notes
- Only supply-chain relationships are traversed by downstream queries.
- NLP/ML members populate disruptions/predictions; Member 1 only persists and serves them.
- ML link scores are served by `POST /api/v1/link-predictions` and are **not** persisted as `:Prediction` risk/delay records.
- `:Prediction` values must come from a validated risk/delay source; do not derive them from a link score.
- `risk_score` is a demo score from 0..100, **not** a calibrated probability.
- Seed dataset is synthetic and not a validated real-world logistics network.
- Deleting an Entity removes connected relationships, including linked event/prediction edges, but not detached event/prediction nodes; manage those through an explicit retention policy for production.
- Version 1 permits business edges without a strict kind-to-kind matrix; agree on rules with the team.

## Integrated research/news view

The local demo imports a connected named SAMPOQ subset as `Entity` nodes with unchanged namespaced ML IDs and `kind="COMPANY"`. Source country remains unknown when the dataset has none. Import does not assign risk scores or transit delays.

`NewsArticle` records store title, description, source, source type, URL, annotation JSON, and matching JSON. `NewsSignal` records store keyword kind, text evidence, detection method, and `verification_status="unverified"`. Unique IDs make re-analysis idempotent.

```text
(:NewsSignal)-[:FROM_ARTICLE]->(:NewsArticle)
(:NewsSignal)-[:MENTIONS]->(:Entity)
```

`MENTIONS` does not assert a confirmed effect. These records are separate from the original `Disruption` and `Prediction` storage concepts. See [local integration guide](integration/local_demo.md).
