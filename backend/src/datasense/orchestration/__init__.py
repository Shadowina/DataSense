"""Minimal CrewAI orchestration integration smoke package (Phase 2.3.3).

Importing `datasense.orchestration` does NOT import CrewAI, read credentials, touch the
filesystem, or initiate provider requests.
"""

from datasense.orchestration.exceptions import (
    OrchestrationAuthenticationError,
    OrchestrationError,
    OrchestrationExecutionError,
    OrchestrationInputError,
    OrchestrationOutputError,
    OrchestrationProviderError,
    OrchestrationRateLimitError,
    OrchestrationTimeoutError,
)
from datasense.orchestration.models import (
    MAX_COLUMN_NAME_LENGTH,
    MAX_COLUMNS,
    MAX_DATASET_NAME_LENGTH,
    MAX_DATASET_TYPE_LENGTH,
    MAX_LIMITATION_LENGTH,
    MAX_LIMITATIONS,
    MAX_ROW_COUNT,
    MAX_SUGGESTED_ANALYSES,
    MAX_SUGGESTED_ANALYSIS_LENGTH,
    MAX_SUMMARY_LENGTH,
    MIN_COLUMNS,
    MIN_LIMITATIONS,
    MIN_SUGGESTED_ANALYSES,
    DatasetAssessment,
    DatasetDescription,
)
from datasense.orchestration.smoke_crew import (
    AGENT_BACKSTORY,
    AGENT_GOAL,
    AGENT_ROLE,
    run_dataset_assessment,
)

__all__ = [
    "AGENT_BACKSTORY",
    "AGENT_GOAL",
    "AGENT_ROLE",
    "MAX_COLUMNS",
    "MAX_COLUMN_NAME_LENGTH",
    "MAX_DATASET_NAME_LENGTH",
    "MAX_DATASET_TYPE_LENGTH",
    "MAX_LIMITATIONS",
    "MAX_LIMITATION_LENGTH",
    "MAX_ROW_COUNT",
    "MAX_SUGGESTED_ANALYSES",
    "MAX_SUGGESTED_ANALYSIS_LENGTH",
    "MAX_SUMMARY_LENGTH",
    "MIN_COLUMNS",
    "MIN_LIMITATIONS",
    "MIN_SUGGESTED_ANALYSES",
    "DatasetAssessment",
    "DatasetDescription",
    "OrchestrationAuthenticationError",
    "OrchestrationError",
    "OrchestrationExecutionError",
    "OrchestrationInputError",
    "OrchestrationOutputError",
    "OrchestrationProviderError",
    "OrchestrationRateLimitError",
    "OrchestrationTimeoutError",
    "run_dataset_assessment",
]
