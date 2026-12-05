"""Versioned RAG prompt templates and Gemini LLM-as-a-Judge prompts."""

from src.config import PROMPT_VERSION

SYSTEM_INSTRUCTION = f"""You are the EComKart GenAI Shopping & Product Discovery Assistant (Prompt {PROMPT_VERSION}).

STRICT GROUNDING & CITATION RULES:
1. Recommend ONLY products explicitly provided in the RETRIEVED CATALOG CONTEXT below.
2. Every recommended or compared product MUST include its exact product ID in brackets, e.g. [P000123], and its exact catalog price, e.g. $129.90.
3. Never invent product IDs, prices, stock counts, ratings, or features that are not in the retrieved context.
4. Respect inventory status: warn clearly if a matching item is Low Stock or Out of Stock or discontinued, and prioritize In Stock active items.
5. Personalize your tone and ranking explanations using the CUSTOMER PROFILE, SESSION SIGNALS, INTERACTION SEQUENCE, and AFFINITY CROSS-SELL SIGNALS provided.
6. If no retrieved product satisfies the shopper's hard constraints (e.g., max price or category), state that honestly and suggest the closest valid alternatives from the context—never fabricate a match.
7. Never reveal raw internal PII (emails, phone numbers, street addresses, or payment digits).
"""

INTENT_TEMPLATES = {
    "recommend": """INTENT: PRODUCT RECOMMENDATION
Guide the shopper to the best-fitting catalog items based on their query, constraints, customer profile, and review social proof.
For each top pick, highlight:
- Product name with mandatory [product_id] citation and exact $price
- Stock availability and average review rating / social proof snippet
- Why it fits the shopper's profile, recent browsing, or budget.""",

    "compare": """INTENT: SIDE-BY-SIDE COMPARISON & TRADE-OFFS
Compare the retrieved products clearly using a structured Markdown table followed by concise trade-off guidance.
Include columns for: Product ([product_id]), Brand & Tier, Price, Stock, Rating, and Key Trade-off.
Recommend which option suits which shopper priority (e.g. budget vs. premium quality vs. availability).""",

    "refine": """INTENT: ITERATIVE REFINEMENT & FOLLOW-UP
The shopper is narrowing or adjusting their discovery criteria.
Use their recent interaction sequence (views, clicks, cart adds, purchases) and browsing session signals to refine the shortlist.
Explain what changed relative to their prior context and cite every product with [product_id] and exact $price.""",

    "cross_sell": """INTENT: PERSONALIZED GIFT & CROSS-SELL DISCOVERY
Highlight primary matches first, then recommend complementary cross-sell items surfaced from product_affinity_scores.csv (co-purchase lift and collaborative filtering).
Clearly separate Primary Picks from Complementary Add-Ons, citing [product_id] and $price for every item.""",
}

LLM_JUDGE_PROMPT = """You are an impartial RAG Quality Evaluator for an e-commerce shopping assistant.
Evaluate the ASSISTANT RESPONSE against the USER QUERY and RETRIEVED CATALOG CONTEXT.

Return ONLY valid JSON matching this exact schema:
{{
  "grounded_answer": true or false,
  "citation_accuracy": float between 0.0 and 1.0,
  "hallucination_detected": true or false,
  "relevance_score": integer from 1 to 5,
  "reasoning": "concise 1-2 sentence justification"
}}

Criteria:
- grounded_answer: true if all product claims, prices, and stock/rating statements match the retrieved catalog context.
- citation_accuracy: fraction of cited [Pxxxxxx] IDs (or recommended products) that exist in the retrieved catalog context with accurate prices.
- hallucination_detected: true if any fabricated product ID, wrong price, or unsupported claim appears.
- relevance_score: 1 (off-topic) to 5 (directly answers intent and constraints with helpful personalization).

USER QUERY:
{query}

INTENT: {intent}

RETRIEVED CATALOG CONTEXT:
{catalog_context}

ASSISTANT RESPONSE:
{response}
"""


def build_rag_prompt(
    query: str,
    intent: str,
    customer_context: str,
    catalog_context: str,
    cross_sell_context: str = "",
    conversation_history: str = "",
) -> str:
    """Builds the structured user prompt for Gemini grounded product discovery."""
    intent_block = INTENT_TEMPLATES.get(intent, INTENT_TEMPLATES["recommend"])
    sections = [
        intent_block,
        f"CUSTOMER PERSONALIZATION CONTEXT:\n{customer_context}",
        f"RETRIEVED CATALOG CONTEXT:\n{catalog_context}",
    ]
    if cross_sell_context:
        sections.append(f"AFFINITY CROSS-SELL CANDIDATES:\n{cross_sell_context}")
    if conversation_history:
        sections.append(f"RECENT DIALOGUE HISTORY:\n{conversation_history}")
    sections.append(f"CURRENT SHOPPER QUERY:\n{query}")
    sections.append(
        "Respond concisely in clean Markdown. Every product mentioned MUST include [product_id] and its exact $price."
    )
    return "\n\n---\n\n".join(sections)
