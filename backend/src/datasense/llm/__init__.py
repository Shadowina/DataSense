"""Centralized LLM configuration, privacy runtime initialization, and native Gemini factory.

Importing `datasense.llm` does NOT import CrewAI, read credentials, touch the filesystem,
or perform network requests.
"""

from datasense.llm.budget import (
    DEFAULT_MAX_PROVIDER_REQUESTS,
    MAX_ALLOWED_PROVIDER_REQUESTS,
    MIN_ALLOWED_PROVIDER_REQUESTS,
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
    ProviderRequestCounters,
    ProviderRequestKind,
    StageProviderBudgetCounters,
    StageScopedProviderBudget,
    attach_provider_request_budget,
    build_budgeted_crewai_llm,
    revalidate_provider_request_budget_config,
)
from datasense.llm.config import (
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    LLMConfig,
)
from datasense.llm.exceptions import (
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMError,
    LLMInitializationError,
    LLMProviderBudgetExceededError,
    LLMProviderError,
    LLMTimeoutError,
)
from datasense.llm.factory import build_crewai_llm, validate_native_gemini_llm
from datasense.llm.runtime import (
    CREWAI_PRIVACY_ENV_DEFAULTS,
    DEFAULT_CREWAI_STORAGE_DIRNAME,
    CrewAIRuntimeState,
    get_crewai_runtime_state,
    get_default_crewai_storage_dir,
    initialize_crewai_runtime,
)

__all__ = [
    "CREWAI_PRIVACY_ENV_DEFAULTS",
    "DEFAULT_CREWAI_STORAGE_DIRNAME",
    "DEFAULT_LLM_MAX_OUTPUT_TOKENS",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_LLM_PROVIDER",
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_TIMEOUT_SECONDS",
    "DEFAULT_MAX_PROVIDER_REQUESTS",
    "MAX_ALLOWED_PROVIDER_REQUESTS",
    "MIN_ALLOWED_PROVIDER_REQUESTS",
    "CrewAIRuntimeState",
    "LLMConfig",
    "LLMConfigurationError",
    "LLMContextOverflowError",
    "LLMError",
    "LLMInitializationError",
    "LLMProviderBudgetExceededError",
    "LLMProviderError",
    "LLMTimeoutError",
    "ProviderRequestBudget",
    "ProviderRequestBudgetConfig",
    "ProviderRequestCounters",
    "ProviderRequestKind",
    "StageProviderBudgetCounters",
    "StageScopedProviderBudget",
    "attach_provider_request_budget",
    "build_budgeted_crewai_llm",
    "build_crewai_llm",
    "get_crewai_runtime_state",
    "get_default_crewai_storage_dir",
    "initialize_crewai_runtime",
    "revalidate_provider_request_budget_config",
    "validate_native_gemini_llm",
]
