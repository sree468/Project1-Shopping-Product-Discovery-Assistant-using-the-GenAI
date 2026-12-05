"""Catalog-aware conversational RAG engine powered by Google Gemini."""

import re
import time
from typing import Any, Iterator

from src.config import DEFAULT_GEMINI_MODEL, PROMPT_VERSION, SLA_LATENCY_MS
from src.data_manager import DataManager
from src.gemini_client import GeminiClientWrapper
from src.guardrails import audit_output_grounding, check_input_guardrails
from src.prompts import build_rag_prompt
from src.vector_store import CatalogVectorStore

CATEGORY_KEYWORDS = {
    "Electronics": ["electronic", "electronics", "laptop", "phone", "headphone", "audio", "camera", "tech", "gadget", "smartwatch"],
    "Sports": ["sport", "sports", "hiking", "running", "fitness", "outdoor", "camping", "gym", "workout", "bike"],
    "Clothing": ["clothing", "apparel", "jacket", "shirt", "shoe", "shoes", "boots", "boot", "dress", "wear", "coat"],
    "Home": ["home", "kitchen", "furniture", "decor", "lamp", "bedding", "appliance", "coffee"],
    "Beauty": ["beauty", "skincare", "makeup", "cosmetic", "serum", "fragrance", "hair"],
    "Books": ["book", "books", "novel", "guide", "reading", "author", "fiction"],
}

SUBCATEGORY_KEYWORDS = {
    "Budget": ["budget", "cheap", "affordable", "inexpensive", "value"],
    "Standard": ["standard", "mid-range", "everyday", "regular"],
    "Premium": ["premium", "luxury", "high-end", "pro", "flagship"],
}


def detect_intent(query: str, requested_intent: str = "auto") -> str:
    """Infers discovery intent (recommend, compare, refine, cross_sell) if set to auto."""
    if requested_intent and requested_intent != "auto":
        return requested_intent
    q = query.lower()
    if any(tok in q for tok in ["compare", " vs ", "versus", "difference", "trade-off", "tradeoff", "which is better"]):
        return "compare"
    if any(tok in q for tok in ["refine", "narrow", "cheaper", "instead", "only show", "filter"]):
        return "refine"
    if any(tok in q for tok in ["gift", "bundle", "pair with", "complement", "cross-sell", "accessories"]):
        return "cross_sell"
    return "recommend"


def parse_query_filters(query: str) -> dict[str, Any]:
    """Extracts structured price, category, tier, and stock constraints from natural language."""
    q = query.lower()
    filters: dict[str, Any] = {
        "categories": [],
        "subcategory": None,
        "min_price": None,
        "max_price": None,
        "in_stock_only": False,
    }

    between = re.search(r"between\s+\$?(\d+(?:\.\d+)?)\s+(?:and|to|-)\s+\$?(\d+(?:\.\d+)?)", q)
    if between:
        lo, hi = float(between.group(1)), float(between.group(2))
        filters["min_price"] = min(lo, hi)
        filters["max_price"] = max(lo, hi)
    else:
        under = re.search(r"(?:under|below|less than|max(?:imum)?|up to)\s+\$?(\d+(?:\.\d+)?)", q)
        if under:
            filters["max_price"] = float(under.group(1))
        over = re.search(r"(?:over|above|more than|min(?:imum)?|at least)\s+\$?(\d+(?:\.\d+)?)", q)
        if over:
            filters["min_price"] = float(over.group(1))

    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", q) for kw in kws):
            filters["categories"].append(cat)

    for sub, kws in SUBCATEGORY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", q) for kw in kws):
            filters["subcategory"] = sub
            break

    if any(tok in q for tok in ["in stock", "available now", "ready to ship"]):
        filters["in_stock_only"] = True

    return filters


def format_catalog_context(items: list[dict[str, Any]]) -> str:
    """Formats retrieved catalog rows into a concise grounding context block."""
    if not items:
        return "No matching catalog items retrieved."
    lines = []
    for item in items:
        lines.append(
            f"- [{item['product_id']}] {item['name']} | Brand: {item['brand']} | "
            f"Category: {item['category']} ({item['subcategory']}) | Price: ${item['price']:.2f} | "
            f"Stock: {item['stock_status']} ({item['stock']} units, status={item['status']}) | "
            f"Rating: {item['review_avg_rating']:.1f}/5 ({item['review_count']} reviews) | "
            f"Description: {item['description']} | Reviews: {item['social_proof']}"
        )
    return "\n".join(lines)


class RAGEngine:
    """Orchestrates retrieval, customer-360 personalization, Gemini generation, and grounding audit."""

    def __init__(
        self,
        data_manager: DataManager,
        vector_store: CatalogVectorStore,
        gemini_client: GeminiClientWrapper | None = None,
        sla_latency_ms: float = SLA_LATENCY_MS,
    ):
        self.dm = data_manager
        self.store = vector_store
        self.gemini = gemini_client or GeminiClientWrapper(model=DEFAULT_GEMINI_MODEL)
        self.sla_latency_ms = sla_latency_ms

    def _prepare_retrieval(
        self,
        query: str,
        customer_id: str,
        intent: str = "auto",
        top_k: int = 5,
        ui_filters: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        resolved_intent = detect_intent(query, intent)
        parsed = parse_query_filters(query)
        ui = ui_filters or {}

        categories = ui.get("categories") or parsed["categories"] or None
        subcategory = ui.get("subcategory") or parsed["subcategory"]
        min_price = ui.get("min_price") if ui.get("min_price") is not None else parsed["min_price"]
        max_price = ui.get("max_price") if ui.get("max_price") is not None else parsed["max_price"]
        min_rating = ui.get("min_rating")
        in_stock_only = bool(ui.get("in_stock_only") or parsed["in_stock_only"])
        exclude_discontinued = ui.get("exclude_discontinued", True)

        customer_360 = self.dm.get_customer_360(customer_id)
        affinity_boost = {
            str(a["product_id"]): float(a.get("composite_affinity", 0.5))
            for a in customer_360.get("affinity_products", [])
        }

        retrieved = self.store.search(
            query=query,
            top_k=top_k,
            category_filter=categories,
            subcategory_filter=subcategory,
            min_price=min_price,
            max_price=max_price,
            min_rating=min_rating,
            in_stock_only=in_stock_only,
            exclude_discontinued=exclude_discontinued,
            affinity_boost=affinity_boost,
        )

        # Cross-sell candidates from product_affinity_scores.csv not already in primary picks
        retrieved_ids = {str(r["product_id"]) for r in retrieved}
        cross_sell_ids = [
            str(a["product_id"])
            for a in customer_360.get("affinity_products", [])
            if str(a["product_id"]) not in retrieved_ids
        ][:2]
        cross_sell_items = self.store.get_by_ids(cross_sell_ids)

        history_str = ""
        if conversation_history:
            turns = conversation_history[-4:]
            history_str = "\n".join(f"{t['role'].upper()}: {t['content'][:300]}" for t in turns)

        catalog_ctx = format_catalog_context(retrieved)
        cross_ctx = format_catalog_context(cross_sell_items) if cross_sell_items else ""

        prompt = build_rag_prompt(
            query=query,
            intent=resolved_intent,
            customer_context=customer_360["prompt_summary"],
            catalog_context=catalog_ctx,
            cross_sell_context=cross_ctx,
            conversation_history=history_str,
        )

        applied_filters = {
            "categories": categories or [],
            "subcategory": subcategory,
            "min_price": min_price,
            "max_price": max_price,
            "min_rating": min_rating,
            "in_stock_only": in_stock_only,
            "exclude_discontinued": exclude_discontinued,
        }

        return {
            "intent": resolved_intent,
            "applied_filters": applied_filters,
            "customer_360": customer_360,
            "retrieved_items": retrieved,
            "cross_sell_items": cross_sell_items,
            "catalog_context": catalog_ctx,
            "prompt": prompt,
        }

    @staticmethod
    def _build_local_fallback_response(
        query: str,
        intent: str,
        customer_360: dict[str, Any],
        retrieved_items: list[dict[str, Any]],
        cross_sell_items: list[dict[str, Any]],
    ) -> str:
        """Deterministic grounded response used when GEMINI_API_KEY is absent or offline."""
        if not retrieved_items:
            return (
                "I could not find any active products in the EComKart catalog matching all of your "
                "current filters. Try broadening your price range or category filter."
            )

        name = customer_360.get("profile", {}).get("display_name", "there")
        segment = customer_360.get("profile", {}).get("segment", "Standard")

        if intent == "compare":
            lines = [
                f"Here is a grounded comparison for **{name}** ({segment} tier) based on your query (`{query}`):",
                "",
                "| Product | Tier & Brand | Price | Stock | Rating |",
                "|---|---|---:|---|---:|",
            ]
            for item in retrieved_items:
                lines.append(
                    f"| **[{item['product_id']}] {item['name']}** | {item['subcategory']} · {item['brand']} | "
                    f"${item['price']:.2f} | {item['stock_status']} | {item['review_avg_rating']:.1f}/5 |"
                )
            lines.append("")
            top = retrieved_items[0]
            lines.append(
                f"**Trade-off summary:** **[{top['product_id']}]** (${top['price']:.2f}) leads semantic relevance "
                f"with {top['review_avg_rating']:.1f}/5 rating ({top['stock_status']})."
            )
            return "\n".join(lines)

        intro = (
            f"Refining your shortlist for **{name}** ({segment} tier) using recent interaction and session signals:"
            if intent == "refine"
            else f"Here are the top grounded catalog matches for **{name}** ({segment} tier):"
        )
        lines = [intro, ""]
        for item in retrieved_items:
            lines.append(
                f"- **[{item['product_id']}] {item['name']}** — **${item['price']:.2f}** "
                f"({item['category']} · {item['subcategory']} · {item['brand']} · "
                f"{item['stock_status']} · {item['review_avg_rating']:.1f}/5 ★)\n"
                f"  - *Why it fits:* {item['description']} *Social proof:* {item['social_proof']}"
            )

        if cross_sell_items:
            lines.append("")
            lines.append("**Complementary Affinity Cross-Sell Picks:**")
            for cs in cross_sell_items:
                lines.append(
                    f"- **[{cs['product_id']}] {cs['name']}** — **${cs['price']:.2f}** "
                    f"({cs['category']} · {cs['stock_status']} · {cs['review_avg_rating']:.1f}/5 ★)"
                )

        return "\n".join(lines)

    def execute_query(
        self,
        query: str,
        customer_id: str = "C000001",
        intent: str = "auto",
        top_k: int = 5,
        ui_filters: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        """Executes the full guarded RAG pipeline and returns response + grounding audit trace."""
        t0 = time.perf_counter()

        guard = check_input_guardrails(query)
        if not guard.allowed:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "response": guard.safe_message,
                "products_recommended": [],
                "retrieved_items": [],
                "cross_sell_products": [],
                "cross_sell_items": [],
                "citations": [],
                "ungrounded_citations": [],
                "grounded_answer": True,
                "citation_accuracy": 1.0,
                "hallucination_detected": False,
                "intent_processed": "escalate" if guard.escalation_triggered else "blocked",
                "filters_applied": {},
                "customer_context": "",
                "catalog_context": "",
                "safety_guardrail_triggered": guard.safety_triggered,
                "escalation_triggered": guard.escalation_triggered,
                "guardrail_reason": guard.reason,
                "latency_ms": latency_ms,
                "sla_compliant": latency_ms <= self.sla_latency_ms,
                "model_used": "guardrail",
                "prompt_version": PROMPT_VERSION,
            }

        prep = self._prepare_retrieval(
            query=query,
            customer_id=customer_id,
            intent=intent,
            top_k=top_k,
            ui_filters=ui_filters,
            conversation_history=conversation_history,
        )
        retrieved = prep["retrieved_items"]
        cross_sell = prep["cross_sell_items"]

        model_used = "local-grounded-fallback"
        generation_error = None

        if not retrieved:
            response_text = (
                "I could not find any products in the EComKart catalog matching your current constraints "
                f"({prep['applied_filters']}). Try raising your budget or clearing category filters."
            )
            model_used = "deterministic-empty-guard"
        elif self.gemini.is_configured:
            try:
                response_text = self.gemini.generate_response(
                    prep["prompt"],
                    model_override=model_override,
                )
                model_used = model_override or self.gemini.model
            except Exception as exc:
                generation_error = str(exc)
                response_text = self._build_local_fallback_response(
                    query, prep["intent"], prep["customer_360"], retrieved, cross_sell
                )
                model_used = "local-grounded-fallback (gemini-error)"
        else:
            response_text = self._build_local_fallback_response(
                query, prep["intent"], prep["customer_360"], retrieved, cross_sell
            )

        audit = audit_output_grounding(response_text, retrieved, cross_sell)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "response": response_text,
            "products_recommended": [str(item["product_id"]) for item in retrieved],
            "retrieved_items": retrieved,
            "cross_sell_products": [str(item["product_id"]) for item in cross_sell],
            "cross_sell_items": cross_sell,
            "citations": audit.valid_citations,
            "ungrounded_citations": audit.ungrounded_citations,
            "grounded_answer": audit.grounded_answer,
            "citation_accuracy": audit.citation_accuracy,
            "hallucination_detected": audit.hallucination_detected,
            "intent_processed": prep["intent"],
            "filters_applied": prep["applied_filters"],
            "customer_context": prep["customer_360"]["prompt_summary"],
            "catalog_context": prep["catalog_context"],
            "safety_guardrail_triggered": False,
            "escalation_triggered": False,
            "guardrail_reason": generation_error or "",
            "latency_ms": latency_ms,
            "sla_compliant": latency_ms <= self.sla_latency_ms,
            "model_used": model_used,
            "prompt_version": PROMPT_VERSION,
        }

    def stream_query(
        self,
        query: str,
        customer_id: str = "C000001",
        intent: str = "auto",
        top_k: int = 5,
        ui_filters: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> tuple[Iterator[str], dict[str, Any]]:
        """Returns a text-chunk iterator (for st.write_stream) and mutable metadata dict populated on completion."""
        t0 = time.perf_counter()
        meta: dict[str, Any] = {
            "prompt_version": PROMPT_VERSION,
            "model_used": "local-grounded-fallback",
            "safety_guardrail_triggered": False,
            "escalation_triggered": False,
        }

        guard = check_input_guardrails(query)
        if not guard.allowed:
            meta.update(
                {
                    "products_recommended": [],
                    "retrieved_items": [],
                    "cross_sell_products": [],
                    "cross_sell_items": [],
                    "citations": [],
                    "ungrounded_citations": [],
                    "grounded_answer": True,
                    "citation_accuracy": 1.0,
                    "hallucination_detected": False,
                    "intent_processed": "escalate" if guard.escalation_triggered else "blocked",
                    "filters_applied": {},
                    "customer_context": "",
                    "safety_guardrail_triggered": guard.safety_triggered,
                    "escalation_triggered": guard.escalation_triggered,
                    "guardrail_reason": guard.reason,
                    "model_used": "guardrail",
                }
            )

            def _guard_gen() -> Iterator[str]:
                yield guard.safe_message
                meta["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                meta["sla_compliant"] = meta["latency_ms"] <= self.sla_latency_ms

            return _guard_gen(), meta

        prep = self._prepare_retrieval(
            query=query,
            customer_id=customer_id,
            intent=intent,
            top_k=top_k,
            ui_filters=ui_filters,
            conversation_history=conversation_history,
        )
        retrieved = prep["retrieved_items"]
        cross_sell = prep["cross_sell_items"]
        meta.update(
            {
                "products_recommended": [str(item["product_id"]) for item in retrieved],
                "retrieved_items": retrieved,
                "cross_sell_products": [str(item["product_id"]) for item in cross_sell],
                "cross_sell_items": cross_sell,
                "intent_processed": prep["intent"],
                "filters_applied": prep["applied_filters"],
                "customer_context": prep["customer_360"]["prompt_summary"],
            }
        )

        def _stream() -> Iterator[str]:
            chunks: list[str] = []
            if not retrieved:
                msg = (
                    "I could not find any products in the EComKart catalog matching your current constraints. "
                    "Try raising your budget or clearing category filters."
                )
                chunks.append(msg)
                meta["model_used"] = "deterministic-empty-guard"
                yield msg
            elif self.gemini.is_configured:
                try:
                    meta["model_used"] = model_override or self.gemini.model
                    for part in self.gemini.stream_response(prep["prompt"], model_override=model_override):
                        chunks.append(part)
                        yield part
                except Exception as exc:
                    meta["guardrail_reason"] = str(exc)
                    meta["model_used"] = "local-grounded-fallback (gemini-error)"
                    fallback = self._build_local_fallback_response(
                        query, prep["intent"], prep["customer_360"], retrieved, cross_sell
                    )
                    chunks.append(fallback)
                    yield fallback
            else:
                fallback = self._build_local_fallback_response(
                    query, prep["intent"], prep["customer_360"], retrieved, cross_sell
                )
                chunks.append(fallback)
                yield fallback

            full_text = "".join(chunks)
            audit = audit_output_grounding(full_text, retrieved, cross_sell)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            meta.update(
                {
                    "citations": audit.valid_citations,
                    "ungrounded_citations": audit.ungrounded_citations,
                    "grounded_answer": audit.grounded_answer,
                    "citation_accuracy": audit.citation_accuracy,
                    "hallucination_detected": audit.hallucination_detected,
                    "latency_ms": latency_ms,
                    "sla_compliant": latency_ms <= self.sla_latency_ms,
                }
            )

        return _stream(), meta
