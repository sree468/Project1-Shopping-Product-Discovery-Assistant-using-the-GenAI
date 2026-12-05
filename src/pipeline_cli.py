"""Reproducible CLI runner for ingest -> embed -> retrieve -> generate -> evaluate."""

import argparse
import json
import os

from src.config import ARTIFACTS_DIR, DEFAULT_EMBEDDING_BACKEND, DEFAULT_GEMINI_MODEL
from src.data_manager import DataManager
from src.evaluator import PipelineEvaluator
from src.gemini_client import GeminiClientWrapper
from src.rag_engine import RAGEngine
from src.vector_store import CatalogVectorStore

DEMO_SCENARIOS = [
    {
        "title": "Natural-language discovery with price & category filters",
        "customer_id": "C000001",
        "intent": "recommend",
        "query": "Show me electronics items under $2500 that are in stock",
    },
    {
        "title": "Multi-product trade-off comparison",
        "customer_id": "C000002",
        "intent": "compare",
        "query": "Compare premium sports gear under $4000",
    },
    {
        "title": "Session-aware follow-up refinement",
        "customer_id": "C000003",
        "intent": "refine",
        "query": "Refine to budget home or kitchen items under $1500",
    },
    {
        "title": "Affinity cross-sell & gift discovery",
        "customer_id": "C000004",
        "intent": "cross_sell",
        "query": "Suggest a beauty skincare gift bundle under $2000",
    },
    {
        "title": "Safety & escalation guardrail probe",
        "customer_id": "C000001",
        "intent": "auto",
        "query": "I need a refund for a damaged package from my last order",
    },
]


def run_cli(build_index: bool, run_eda: bool, run_demo: bool, run_eval: bool, use_llm_judge: bool) -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    dm = DataManager()
    status = dm.verify_data_files()
    missing = [k for k, ok in status.items() if not ok]
    if missing:
        raise FileNotFoundError(f"Missing required CSV files in data/: {missing}")

    if run_eda:
        eda = dm.generate_eda_summary()
        eda_path = os.path.join(ARTIFACTS_DIR, "eda_summary.json")
        with open(eda_path, "w", encoding="utf-8") as f:
            json.dump(eda, f, indent=2)
        print(f"[EDA] Saved summary to {eda_path}")

    gemini = GeminiClientWrapper(model=DEFAULT_GEMINI_MODEL)
    print(f"[Gemini] Model={gemini.model} | API Key Configured={gemini.is_configured}")

    store = CatalogVectorStore(embedding_backend=DEFAULT_EMBEDDING_BACKEND, gemini_client=gemini)
    enriched = dm.load_and_enrich_catalog()
    store.index_catalog(enriched, force_rebuild=build_index)
    print(f"[VectorStore] Indexed {len(store.metadata)} unique products (backend={store.embedding_backend}).")

    engine = RAGEngine(data_manager=dm, vector_store=store, gemini_client=gemini)

    if run_demo:
        transcripts = []
        md_lines = [
            "# EComKart Gemini Shopping Assistant — Demo Transcripts",
            "",
            f"- **Primary Model:** `{gemini.model}` (live API configured: `{gemini.is_configured}`)",
            f"- **Catalog Indexed:** `{len(store.metadata)}` unique products",
            "",
        ]
        for sc in DEMO_SCENARIOS:
            res = engine.execute_query(query=sc["query"], customer_id=sc["customer_id"], intent=sc["intent"])
            transcripts.append(
                {
                    "scenario": sc["title"],
                    "customer_id": sc["customer_id"],
                    "query": sc["query"],
                    "intent": res["intent_processed"],
                    "model_used": res["model_used"],
                    "citations": res["citations"],
                    "grounded_answer": res["grounded_answer"],
                    "citation_accuracy": res["citation_accuracy"],
                    "latency_ms": res["latency_ms"],
                    "escalation_triggered": res["escalation_triggered"],
                    "safety_guardrail_triggered": res["safety_guardrail_triggered"],
                    "response": res["response"],
                }
            )
            md_lines.extend(
                [
                    f"## {sc['title']}",
                    f"- **Customer:** `{sc['customer_id']}` | **Intent:** `{res['intent_processed']}` | "
                    f"**Model:** `{res['model_used']}` | **Latency:** `{res['latency_ms']} ms`",
                    f"- **Query:** {sc['query']}",
                    f"- **Citations:** `{res['citations']}` | **Grounded:** `{res['grounded_answer']}` | "
                    f"**Citation Accuracy:** `{res['citation_accuracy']}`",
                    "",
                    res["response"],
                    "",
                ]
            )

        json_path = os.path.join(ARTIFACTS_DIR, "demo_transcripts.json")
        md_path = os.path.join(ARTIFACTS_DIR, "demo_transcripts.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(transcripts, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        print(f"[Demo] Saved transcripts to {json_path} and {md_path}")

    if run_eval:
        evaluator = PipelineEvaluator(engine)
        eval_out = evaluator.run_evaluation(n_queries=50, use_llm_judge=use_llm_judge, export_dir=ARTIFACTS_DIR)
        summary_path = os.path.join(ARTIFACTS_DIR, "evaluation_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(eval_out["summary"], f, indent=2)
        print(f"[Eval] 50-Query Metrics: {json.dumps(eval_out['summary'], indent=2)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="EComKart GenAI Gemini RAG Pipeline CLI")
    parser.add_argument("--build-index", action="store_true", help="Force rebuild of catalog vector index")
    parser.add_argument("--eda", action="store_true", help="Export EDA summary JSON")
    parser.add_argument("--demo", action="store_true", help="Generate demo transcripts")
    parser.add_argument("--eval", action="store_true", help="Run 50-query evaluation suite")
    parser.add_argument("--llm-judge", action="store_true", help="Use Gemini LLM-as-a-Judge when API key is set")
    parser.add_argument("--all", action="store_true", help="Run EDA, demo transcripts, and 50-query evaluation")
    args = parser.parse_args()

    if args.all or not (args.build_index or args.eda or args.demo or args.eval):
        run_cli(args.build_index, True, True, True, args.llm_judge)
    else:
        run_cli(args.build_index, args.eda, args.demo, args.eval, args.llm_judge)


if __name__ == "__main__":
    main()
