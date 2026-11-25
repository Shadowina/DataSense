# Database Schema (MVP proposal)

Use UUID primary keys and UTC timestamps. Add migrations with Alembic when persistence is introduced.

## users
- id UUID PK
- email unique, not null
- password_hash not null (never store plaintext)
- created_at, updated_at

## datasets
- id UUID PK
- user_id UUID FK users
- original_filename
- storage_key (private object/storage identifier; not a public path)
- file_size_bytes
- sha256
- row_count
- column_count
- schema_json JSONB
- profile_json JSONB
- status
- created_at, deleted_at nullable

## analyses
- id UUID PK
- user_id UUID FK users
- dataset_id UUID FK datasets
- question
- status
- model_provider
- model_name
- started_at, completed_at
- error_code, error_summary nullable
- created_at

## analysis_events
- id UUID PK
- analysis_id UUID FK analyses
- sequence_number
- stage
- agent_name nullable
- tool_name nullable
- status
- duration_ms nullable
- attempt_number
- input_summary nullable
- output_summary nullable
- metadata_json JSONB
- created_at

## evidence
- id UUID PK
- analysis_id UUID FK analyses
- evidence_type
- description
- query_fingerprint nullable
- query_text_redacted nullable
- result_json JSONB (bounded)
- created_at

## findings
- id UUID PK
- analysis_id UUID FK analyses
- title
- description
- metric_name nullable
- metric_value_json JSONB nullable
- evidence_ids JSONB
- verification_status
- limitations_json JSONB
- created_at

## reports
- id UUID PK
- analysis_id UUID FK analyses unique
- report_json JSONB
- created_at

## Relationships and access
- A user owns datasets and analyses.
- Every dataset/analysis read, update, and delete must enforce ownership.
- Deleting a dataset should cascade or explicitly clean associated analysis metadata and stored objects according to retention policy.
- Consider storing large results outside JSONB; keep database JSON bounded.
