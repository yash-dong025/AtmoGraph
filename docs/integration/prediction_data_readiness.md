# Proper risk and delay prediction: evidence decision

Assessment date: 9 December 2026. This assessment does not train a model or generate a company-risk probability or delay estimate.

## Decision from actual repository evidence

Preserve the existing GraphSAGE checkpoint. It predicts links on the original research context and is uncalibrated. Live supplier evidence improves source coverage; it does not change the learning task or establish outcome labels.

The read-only audit is reproducible:

```bash
.venv/bin/python ml/reports/prediction_readiness.py
```

The command reads the existing label CSVs and inference manifest, reports their fingerprints, and writes JSON only to standard output. It never loads pickle/checkpoint weights, contacts a provider, fits a model or writes datasets. A successful audit exit code means the evidence was inspected, not that a forecast is ready.

Current results:

- **Company risk:** 130,020 rows, zero populated risk labels. Every status is `not_available`. There are no verified company interruption outcomes to train or validate a forecast.
- **Shipment delay:** 156,488 classification records: 155,488 marked synthetic SynDelay records, and 1,000 Smart Logistics records whose synthetic status is unspecified. Blank status remains unknown. These records do not establish verified planned/actual arrival histories or a delay-days target.
- The artifact directory contains experiment summaries, not an independently validated company-risk or delay-days estimator. A saved filename or metric would not by itself establish such validity.

The audit reports `blocked` when required outcomes are absent and `needs_review` if company labels become populated. It never declares a future model production-ready from a row count, label flag or estimator filename. No fake score of zero is returned.

## Sources checked before acquiring more data

### DataCo: candidate for provenance audit, not verified carrier truth

The [original Mendeley DataCo dataset](https://data.mendeley.com/datasets/8gx2fvg2k6/5) identifies Version 5, 12 March 2019, DOI `10.17632/8gx2fvg2k6.5`, under CC BY 4.0. Its description attributes data to DataCo Global. That statement does not supply auditable carrier-event lineage or establish fitness for current operational prediction.

The [publisher's discoverable dictionary](https://data.mendeley.com/datasets/8gx2fvg2k6/1/files/29dc7b05-dda6-4834-8354-5b5cc44430df) is Version 1; verify it against Version 5 before use. Realized shipping duration and final late-delivery status would be outcomes, not legitimate order-time predictors. Historical customer, email, password or address columns are unnecessary for this project and were not downloaded. The dataset was not acquired or promoted to verified training data in this task.

### Authorized shipment events: preferred operational input

[DCSA's current Track & Trace reference](https://reference.dcsa.org/content/standards/releases/track-and-trace/v3) specifies event exchange; it does not provide a free shipment-outcome dataset. Provider adapters must match the provider's implemented version. For example, [MSC's official onboarding document](https://developerportal.msc.com/content/TnT_Subscription_Customer_Onboarding.pdf) describes customer-specific actual-movement/ETA subscriptions and DCSA 2.2. Onboarding, connection details and permission are required; no authorized operational subscription is configured here. Price and access terms were not verified.

[BTS FLOW](https://www.bts.gov/flow) uses confidential participant logistics inputs and provides aggregated/anonymized regional information. Those aggregates cannot substitute for company- or shipment-level outcomes. No restricted participant records were accessed.

### SEC events: useful evidence, not automatic disruption labels

The [official Form 8-K](https://www.sec.gov/about/forms/form8-k.pdf) distinguishes bankruptcy (Item 1.03), material cybersecurity incidents (1.05), and earnings/results (2.02). None automatically proves an operational supply interruption. Filing/acceptance dates can follow onset or materiality determination. Review the actual event, affected facility/company and information-availability time. Absence of a filing or news mention never establishes a reliable negative label.

## Minimum data contracts before fitting a separate baseline

### Company interruption outcome

Agree on the company/facility unit, interruption definition, materiality/severity criteria and forecast horizon before labeling. For each prediction/outcome record retain:

- Canonical company/facility identity and source-backed association.
- Prediction time, horizon end, and information available at prediction time.
- Reviewed onset/resolution, event type and supporting evidence.
- Publication/record availability times, source provenance and adjudication state.
- Follow-up end/completeness and explicit unknown/censoring state.

A negative outcome requires complete reliable follow-up. Unmentioned or unobserved companies stay unknown. Deduplicate syndicated articles and shared event clusters before splitting. Do not use caller-supplied `Entity.risk_score`, link scores, news sentiment or keyword counts as ground-truth risk.

### Shipment arrival/delay outcome

Use an authorized carrier or shipper history with pseudonymous shipment/leg identifiers. Retain:

- Provider, permission/provenance, milestone, location and timezone.
- Prediction time and the promised arrival value known at that time.
- Actual arrival, when that outcome became available, and event correction history.
- Cancellation, incomplete journeys and censoring explicitly.

Freeze the promise at prediction time. Decide whether the target is signed delay `(actual - promised)` in days or nonnegative lateness `max(0, actual - promised)`; do not silently switch between them. Exclude final status, realized duration, actual arrival and future ETA revisions from earlier prediction features.

## Evaluation and training gate

For risk, compare against a transparent prevalence/reference baseline using temporal and company/event holdouts. Report PR-AUC, Brier/log loss, reliability/calibration, subgroup coverage and uncertainty at realistic prevalence. Fit calibration only on separate validation data and reserve a future test window.

For delay, separate orders/legs and time windows, measure MAE and distribution/quantile coverage, and inspect missingness and cancellations. A random shipment split alone does not establish future operational accuracy.

No existing artifact supports defensible reuse for these targets. A separate baseline may need training after source authenticity, target definition and prospective evaluation data exist. Retraining the link-prediction GNN is neither necessary for supplier expansion nor a substitute for those outcomes. No training was performed in this task.

## Practical next input

The next requirement for proper prediction is an authorized, provenance-backed carrier/shipper history and reviewed company outcomes. Data acquisition and outcome review must precede model choice. Until those inputs exist, use reviewed supplier evidence and explicit coverage limits; do not display fabricated company-risk or delay values.
