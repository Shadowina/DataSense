# API Specification (MVP — Proposed)

> **Status: Proposed (Phase 4 — Not Implemented).** No FastAPI endpoints or HTTP services exist yet in the repository; this specification defines the target Phase 4 API contract over the Phase 3 AI engine.

Base path: `/api/v1`. All responses use JSON except CSV upload. Use consistent error envelopes and request IDs.

## Datasets
### POST `/datasets`
Multipart upload with `file`.
Returns: `{ "dataset_id": "...", "status": "processing" }`

### GET `/datasets`
Returns current user's datasets, paginated.

### GET `/datasets/{dataset_id}`
Returns metadata and processing status.

### GET `/datasets/{dataset_id}/profile`
Returns row/column counts, schema, quality metrics, and warnings.

### DELETE `/datasets/{dataset_id}`
Deletes the user's dataset and associated stored file/derived records according to policy.

## Analyses
### POST `/analyses`
Request:
```json
{
  "dataset_id": "uuid",
  "question": "Which region had the largest revenue decline?",
  "analysis_type": "exploratory"
}
```
Response:
```json
{
  "analysis_id": "uuid",
  "status": "queued"
}
```

### GET `/analyses/{analysis_id}`
Returns status, stage, timestamps, and safe error summary.

### GET `/analyses/{analysis_id}/results`
Returns structured findings, evidence references, chart specifications, limitations, and report.

### GET `/analyses/{analysis_id}/trace`
Returns ordered, redacted execution events.

## Error model
```json
{
  "error": {
    "code": "INVALID_DATASET",
    "message": "The uploaded CSV could not be processed.",
    "request_id": "uuid"
  }
}
```

## API rules
- Validate all request bodies with Pydantic.
- Enforce ownership on every resource.
- Use appropriate HTTP status codes.
- Limit upload and response sizes.
- Never return private storage paths, secrets, raw stack traces, or unrestricted SQL internals.
- Add rate limits and request timeouts before public deployment.
- For the earliest vertical slice, synchronous analysis may be used locally; introduce a worker/queue before long-running public use.
