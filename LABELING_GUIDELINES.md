# Labeling guidelines — blocked pending an approved target definition

## Current status

The survey workbook removed from the repository did not contain a validated mental-health risk target. Its consent field is not a target, and the final free-response question is not a target. Do not infer risk labels from open text, encode survey responses into severity levels, or use model-generated labels as ground truth. No training or clinical-performance claims are valid until this document is completed and the resulting labels are reviewed.

Any original questionnaire responses are sensitive. Keep any source data, annotations, and row-level labels access-controlled. Do not include identifiers, free-response text, or individual labels in logs, screenshots, test fixtures, or benchmark reports.

## Required decisions before labeling

An accountable research or clinical supervisor must define and approve all of the following before labels are created:

- **Intended construct:** the specific, non-diagnostic screening outcome being measured.
- **Target classes:** explicit names and operational definitions for every class. No class names or thresholds are proposed here because the current project provides no validated basis for them.
- **Reference source:** an approved instrument, documented response rubric, or qualified human review process that can consistently assign each class.
- **Time window:** when the target is measured relative to the survey features.
- **Use and consent:** permission for this purpose, retention, access, and any sharing or publication.
- **Exclusion and uncertainty rules:** how to handle incomplete, contradictory, ambiguous, or withdrawn responses.

Record the approved decisions below before accepting labels:

| Item | Approved definition / reference |
|---|---|
| Intended construct | Pending |
| Target classes and operational definitions | Pending |
| Reference instrument / rubric | Pending |
| Time window | Pending |
| Labeler qualifications | Pending |
| Ambiguous / missing-label procedure | Pending |
| Adjudication procedure | Pending |
| Consent / data-use approval reference | Pending |
| Approval date and responsible reviewer | Pending |

When the review is complete, copy [`docs/label-schema.template.json`](docs/label-schema.template.json) to a separate approved schema file and fill in the target, class values/names/definitions, reference procedure, and approval metadata. The training CLI requires that file and verifies that observed class values match its definitions. The template's `pending` status is intentionally rejected. Do not store participant annotations in the schema.

## Human review procedure (to be specified and approved)

Do not treat a model score as a human label. Once an approved protocol exists, use at least one trained labeler for every record and a second independent reviewer for an agreed subset. Have a qualified reviewer adjudicate disagreements without seeing model predictions. Track agreement and uncertainty in a protected audit record. Exclude unresolved labels from supervised training; report how many labels were excluded in aggregate.

## Limitations and intended use

Even after a valid labeling protocol is approved, the model is a research prototype for evaluating preprocessing and model-comparison methods. It is not a clinical diagnostic tool, care recommendation, emergency detector, or substitute for qualified human support. Validation on a small convenience sample would not establish clinical validity, fairness, or suitability for deployment.
