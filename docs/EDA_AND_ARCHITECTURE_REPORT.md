# EComKart GenAI Shopping & Product Discovery Assistant — EDA & Architecture Report

## 1. Executive Summary & Gemini Model Selection
This project implements a catalog-aware conversational product discovery assistant using **Google Gemini** (`google-genai` SDK) in place of OpenAI / Azure OpenAI.

| Component | Legacy Reference | Implemented Gemini Architecture | Justification |
|---|---|---|---|
| **Chat Generation** | GPT-4 / Azure OpenAI | `gemini-2.5-flash` (primary), `gemini-2.5-pro` (complex trade-offs) | Sub-second streaming latency (`<3000 ms` SLA), low per-token cost, native `system_instruction`, and strict safety settings. |
| **Catalog Embeddings** | `text-embedding-ada-002` | `all-MiniLM-L6-v2` (local cached default) + `gemini-embedding-001` (API option) | Local 384-dim embeddings avoid rate limits and API costs when indexing 20,000 SKUs offline, with persistent `.cache/` disk caching. |
| **LLM-as-a-Judge** | GPT-4 Judge | `gemini-2.5-flash` (`response_mime_type="application/json"`) | Deterministic `temperature=0.0` JSON grading for groundedness, citation accuracy, hallucination, and relevance. |

---

## 2. Exploratory Data Analysis (EDA) & Data Quality Findings
All 7 synthetic datasets in `data/` were audited prior to indexing:

| Dataset | Raw Rows | Clean Rows | Primary Key | Data Quality & Cleaning Applied |
|---|---:|---:|---|---|
| `products.csv` | 77,548 | 20,000 | `product_id` | Repeated 20,000-row blocks deduplicated on `product_id`; derived `stock_status` (`In Stock`, `Low Stock`, `Out of Stock`). |
| `product_reviews.csv` | 155,991 | 155,991 | `review_id` | 100% `product_id` coverage against `products.csv`; aggregated into `review_count`, `review_avg_rating`, and recent `social_proof` snippets. |
| `customers.csv` | 93,551 | 93,551 | `customer_id` | Unique customer master records (`C000001`–`C093551`); PII fields (`email`, `phone`, `street_address`) stripped before LLM prompt injection. |
| `orders.csv` | 114,387 | 114,387 | `order_id` | ~62.5% `customer_id` overlap with `customers.csv`; used for historical order summaries and conversion outcome validation. |
| `customer_interactions.csv` | 161,533 | 161,532 | `interaction_id` | Line 46,997 contained a malformed/concatenated CSV row (16 fields vs. 9); handled safely via `on_bad_lines="skip"`. |
| `browsing_session_summaries.csv` | 131,560 | 20,000 | `session_id` | Deduplicated on `session_id`; aggregated per customer (`conversion_rate`, `bounce_rate`, `avg_pages_viewed`, `primary_device`). |
| `product_affinity_scores.csv` | 190,968 | 190,968 | `affinity_id` | 100% `product_id` match; used for personalized affinity re-ranking and complementary cross-sell recommendations. |

### Dataset Join Diagram
```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : "customer_id"
    CUSTOMERS ||--o{ CUSTOMER_INTERACTIONS : "customer_id"
    CUSTOMERS ||--o{ BROWSING_SESSION_SUMMARIES : "customer_id"
    CUSTOMERS ||--o{ PRODUCT_AFFINITY_SCORES : "customer_id"
    PRODUCTS ||--o{ PRODUCT_REVIEWS : "product_id"
    PRODUCTS ||--o{ CUSTOMER_INTERACTIONS : "product_id"
    PRODUCTS ||--o{ PRODUCT_AFFINITY_SCORES : "product_id"
```

---

## 3. RAG Pipeline, Prompt Versioning & Safety Guardrails
- **Pipeline Stages (`src/rag_engine.py`)**: `Ingest -> Deduplicate & Enrich -> Embed & Cache -> Metadata Filter + Cosine Search + Affinity Re-rank -> Personalize (Customer 360) -> Gemini Generate -> Output Citation Audit`.
- **Prompt Versioning (`v2.0-gemini` in `src/prompts.py`)**: Separate templates for `recommend`, `compare`, `refine`, and `cross_sell` intents enforcing mandatory `[Pxxxxxx]` citations and exact `$price` quoting.
- **Safety & Grounding Guardrails (`src/guardrails.py`)**:
  - **Pre-generation**: Blocks prompt-injection phrases, blocks PII extraction attempts, and routes refund/damaged-order/account-support queries to `escalation_triggered = True`.
  - **Post-generation**: Regex-extracts every cited `P\d{6}` identifier and verifies 100% membership in retrieved + cross-sell candidate sets.

---

## 4. Reproducibility, Limitations & Production Next Steps
- **Reproducibility**: `RANDOM_SEED = 42` (`src/config.py`) governs the 50-query test suite sampling; embeddings are cached deterministically in `.cache/`.
- **Limitations**: Synthetic `products.csv` descriptions and review texts are Lorem/Faker-style placeholders, so semantic differentiation relies heavily on structured attributes (`category`, `subcategory`, `brand`, `price`, `stock`, `avg_rating`) alongside text embeddings.
- **Production Next Steps**:
  1. Migrate from in-memory NumPy cosine index to managed vector DB (pgvector / Vertex AI Vector Search / Qdrant) for live inventory updates.
  2. Replace synthetic text with real SKU specifications and run hybrid BM25 + dense retrieval.
  3. Enable continuous Gemini LLM-as-a-Judge telemetry on production chat logs.
