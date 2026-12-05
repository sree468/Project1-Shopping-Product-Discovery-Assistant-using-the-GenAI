"""Central configuration, reproducibility seeds, and model selection metadata."""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
CACHE_DIR = os.path.join(ROOT_DIR, ".cache")
ARTIFACTS_DIR = os.path.join(ROOT_DIR, "artifacts")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")

RANDOM_SEED = 42
PROMPT_VERSION = "v2.0-gemini"
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-2.5-flash")
DEFAULT_EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local")
SLA_LATENCY_MS = 3000.0

SUPPORTED_GEMINI_MODELS = {
    "gemini-2.5-flash": {
        "role": "Primary conversational discovery & LLM-judge",
        "latency_tier": "Low (~400-1200 ms)",
        "cost_tier": "Low",
        "rationale": (
            "Best latency-to-quality balance for multi-turn retail RAG, structured JSON "
            "grounding, and 50-query LLM-judge evaluation within interactive SLA targets."
        ),
    },
    "gemini-2.5-pro": {
        "role": "Complex multi-product trade-off synthesis",
        "latency_tier": "Moderate (~1500-3000 ms)",
        "cost_tier": "Higher",
        "rationale": (
            "Stronger deep reasoning for nuanced comparisons across technical specs, "
            "gift bundles, and multi-constraint queries."
        ),
    },
    "gemini-2.0-flash": {
        "role": "High-throughput fallback",
        "latency_tier": "Very Low",
        "cost_tier": "Very Low",
        "rationale": "Fast fallback model for high-volume batch classification and routing.",
    },
}


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable runtime settings for reproducible pipeline execution."""

    data_dir: str = DATA_DIR
    cache_dir: str = CACHE_DIR
    artifacts_dir: str = ARTIFACTS_DIR
    random_seed: int = RANDOM_SEED
    prompt_version: str = PROMPT_VERSION
    gemini_model: str = DEFAULT_GEMINI_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    embedding_backend: str = DEFAULT_EMBEDDING_BACKEND
    local_embedding_model: str = LOCAL_EMBEDDING_MODEL
    gemini_embedding_model: str = GEMINI_EMBEDDING_MODEL
    top_k: int = 5
    sla_latency_ms: float = SLA_LATENCY_MS
    temperature: float = 0.2
    required_files: tuple[str, ...] = field(
        default_factory=lambda: (
            "products.csv",
            "product_reviews.csv",
            "customers.csv",
            "orders.csv",
            "customer_interactions.csv",
            "browsing_session_summaries.csv",
            "product_affinity_scores.csv",
        )
    )
