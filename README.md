---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-5620980a6bd64d3e**

[Dataset website](https://earino.github.io/factory-toronto-coa-refusal/versions/v-5620980a6bd64d3e/) · [GitHub release](https://github.com/earino/factory-toronto-coa-refusal/releases/tag/v-5620980a6bd64d3e) · [Hugging Face](https://huggingface.co/datasets/earino/factory-toronto-coa-refusal/tree/v-5620980a6bd64d3e) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: d5081c18c17c7801c958d7afeee9e4dc1a38b316dc92778b9da7462935182ac0
<!-- /dataset-factory:links -->

# Will a newly filed Toronto Committee of Adjustment application be refused? Forward refusal prediction at intake

Will a newly filed Committee of Adjustment application for a minor variance or consent be refused when the panel decides it?

Derived from City of Toronto (City of Toronto Open Data Portal). This is not its official product.

Prediction time: At application receipt (IN_DATE), before any hearing date exists. Only intake-recorded attributes and the applicant DESCRIPTION are used. IN_DATE itself is shipped as the time column only, declared as a carry column, and is not a model input. Later fields are excluded: HEARING_DATE, TIME_OF_MEETING, MEETING_LOCATION, APPEAL_EXPIRY_DATE, OMB_ORDER_DATE, OMB_DESCISION, ANYONE_OBJECT_AT_MEETING, NUMBER_OF_LOTS_CREATED, CONDITION_EXPIRY_DATE, STATUSDESC, FINALDATE, COMMUNITY_MEETING_DATE, COMMUNITY_MEETING_TIME, COMMUNITY_MEETING_LOCATION, APPLICATION_URL, CONTACT_NAME, CONTACT_PHONE and CONTACT_EMAIL.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.536786467973924,
    "brier": 0.04898049643598454
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.0486458550265832
  },
  "calendar_identity": {
    "auc": 0.46852500786104906,
    "brier": 0.04893833339187365
  }
}
```

## Limitations

- Refusal is a minority outcome (2,362 of 29,568 Approved+Refused records, about 8%), so plain accuracy is dominated by an always-approve rule; the task is only informative under ranking or threshold metrics, which are not measured here.
- The resource is defined by closure, not filing: pre-2017 filings appear only if they closed late, so they are excluded. The earliest row is a 2000 filing with a blank decision and STATUSDESC 'Cancelled'.
- Withdrawn, deferred, 'Approved with Conditions' and blank-decision records are excluded, which conditions the cohort on reaching a contested decision; withdrawal may itself follow an expected refusal.
- No official prose field dictionary is published: the CKAN schema gives names and types only, so meanings here are inferred from the City's programme description and from sampled values. The source misspells C_OF_A_DESCISION and OMB_DESCISION; those names are preserved literally.
- The publication does not state exactly when SUB_TYPE, WORK_TYPE and ZONING_DESIGNATION are stamped. They are treated as intake fields because they describe the application as filed, but if staff revise them during review this would be a mild post-decision-instant leak.
- WARD_NUMBER and WARD_NAME are not comparable across the 2018 ward-boundary change, so ward is not used as a feature; PLANNING_DISTRICT and COMMUNITY are used instead.
- Zoning and policy changed materially over the window (ZAP-era designations, the 2023 multiplex rules, COVID-era virtual hearings), so the chronological holdout is a real distribution shift, not a clean replication.
- 'Approved' is coarse: conditions attached to an approval are not captured, and 'Approved with Conditions' exists as a separate, rare value (23 records).
- DESCRIPTION is applicant-written, varies in length and specificity, and can omit the actual variance requested, so it is a noisy text feature.
- Repeat applications at the same address exist. No prior-application, prior-decision or address-history features are used, but residual dependence between rows remains possible.
- OGL-Toronto excludes personal information and third-party rights. The CONTACT_* columns are dropped, but DESCRIPTION is applicant-authored and may contain identifying detail such as names, so it should be scrubbed before any redistribution of the derived dataset.
- Retrospective research, not a forecasting claim: the source is a current snapshot of closed applications, with no historical publication ledger or full-row availability record.
- No official prose field dictionary: meanings are inferred from the City programme description and sampled values; SUB_TYPE, WORK_TYPE and ZONING_DESIGNATION are assumed to be intake-stamped.
- The table is defined by closure, not filing, so pre-2017 filings appear only if they closed late; the 2017-07-01 floor and fixed windows handle this.
- Refusal is a minority outcome, about 8% of Approved plus Refused records; plain accuracy is dominated by an always-approve rule and no ranking metric is measured here.
- Deferred, Withdrawn, Approved with Conditions, blank and other decisions are excluded, conditioning the cohort on reaching a contested final decision.
- DESCRIPTION is applicant-written and may contain personal detail; CONTACT fields are dropped but DESCRIPTION should be scrubbed before redistribution.
- Ward fields are not used because of the 2018 boundary change; PLANNING_DISTRICT and COMMUNITY are used instead.
- Repeat applications at the same address remain possible; no prior-application, prior-decision or address-history features are shipped, so no label-derived rate or persistence term is carried across rows.
- Zoning and hearing practice changed over 2017-2023, so the chronological holdout is a distribution-shift test, not a clean replication.
- Unknown decision values are never mapped to negative labels; rows with other decisions are excluded.
- Measurements declare a unit and frame only for the shipped receipt timestamp and the shipped postal field; no numeric magnitude column is shipped, so no unit conversion, threshold or external standard applies to this task.
- The receipt timestamp is carried as the shipped time column and is not a model input; no feature is derived from it beyond the split window assignment.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
