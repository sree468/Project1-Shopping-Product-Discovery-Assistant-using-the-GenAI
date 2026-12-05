"""Streamlit web interface for the EComKart GenAI Shopping & Product Discovery Assistant (Google Gemini)."""

import os
import sys
import pandas as pd
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.config import DEFAULT_GEMINI_MODEL, PROMPT_VERSION, SUPPORTED_GEMINI_MODELS
from src.data_manager import DataManager
from src.evaluator import PipelineEvaluator
from src.gemini_client import GeminiClientWrapper
from src.rag_engine import RAGEngine
from src.vector_store import CatalogVectorStore

st.set_page_config(
    page_title="EComKart Gemini Shopping Assistant",
    page_icon=":material/shopping_bag:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading retail datasets and catalog vector index...")
def load_pipeline_resources() -> tuple[DataManager, CatalogVectorStore, pd.DataFrame, list[str]]:
    dm = DataManager()
    enriched_df = dm.load_and_enrich_catalog()
    store = CatalogVectorStore(embedding_backend="local")
    store.index_catalog(enriched_df)
    sample_customers = dm.get_sample_customers(limit=50)
    return dm, store, enriched_df, sample_customers


@st.cache_data(max_entries=200)
def cached_customer_360(_dm: DataManager, customer_id: str) -> dict:
    return _dm.get_customer_360(customer_id)


@st.cache_data(ttl="1h")
def cached_eda_summary(_dm: DataManager) -> dict:
    return _dm.generate_eda_summary()


def render_product_cards(items: list[dict], heading: str = "Grounded catalog picks") -> None:
    if not items:
        return
    st.caption(heading)
    cols = st.columns(min(len(items), 3))
    for idx, item in enumerate(items[:3]):
        with cols[idx].container(border=True, height="stretch"):
            stock_color = (
                "green"
                if item["stock_status"] == "In Stock"
                else ("orange" if item["stock_status"] == "Low Stock" else "red")
            )
            st.markdown(f"**{item['name']}**")
            st.caption(f"`{item['product_id']}` · {item['brand']} · {item['category']} ({item['subcategory']})")
            with st.container(horizontal=True):
                st.badge(f"${item['price']:,.2f}", color="blue")
                st.badge(item["stock_status"], color=stock_color)
                st.badge(f"{item['review_avg_rating']:.1f}/5", icon=":material/star:", color="orange")
            st.caption(item["description"])


def main() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("eval_result", None)
    st.session_state.setdefault("pending_prompt", None)

    dm, store, enriched_df, sample_customers = load_pipeline_resources()
    all_categories = sorted(enriched_df["category"].dropna().unique().tolist())

    # Sidebar: global filters and Gemini runtime configuration only
    with st.sidebar:
        st.subheader("Gemini configuration", anchor=False)
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not env_key or env_key == "your_gemini_api_key_here":
            try:
                env_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
            except Exception:
                env_key = ""
        if env_key == "your_gemini_api_key_here":
            env_key = ""

        api_key_input = st.text_input(
            "Gemini API key",
            value=env_key,
            type="password",
            help="Set GEMINI_API_KEY in .env or paste here. Runs in local grounded fallback mode if empty.",
        )
        selected_model = st.selectbox(
            "Gemini model",
            options=list(SUPPORTED_GEMINI_MODELS.keys()),
            index=0,
        )
        if api_key_input.strip():
            st.badge("Gemini live mode", icon=":material/bolt:", color="green")
        else:
            st.badge("Offline grounded fallback", icon=":material/shield:", color="orange")

        st.subheader("Shopper & retrieval filters", anchor=False)
        customer_id = st.selectbox("Active shopper ID", options=sample_customers, index=0)
        intent_mode = st.segmented_control(
            "Discovery intent",
            options=["auto", "recommend", "compare", "refine", "cross_sell"],
            default="auto",
        )
        selected_categories = st.multiselect("Categories", options=all_categories, default=[])
        selected_tier = st.selectbox("Product tier", options=["All", "Budget", "Standard", "Premium"], index=0)
        max_price_limit = st.slider("Max price ($)", min_value=50, max_value=10000, value=10000, step=50)
        in_stock_only = st.toggle("In stock only", value=False)
        top_k = st.slider("Top-K retrieved items", min_value=2, max_value=8, value=4)

        if st.button("Clear chat history", icon=":material/delete:", width="stretch"):
            st.session_state.messages = []
            st.rerun()

        st.caption(f"Prompt {PROMPT_VERSION} · {len(enriched_df):,} SKUs indexed")

    ui_filters = {
        "categories": selected_categories,
        "subcategory": None if selected_tier == "All" else selected_tier,
        "max_price": None if max_price_limit >= 10000 else float(max_price_limit),
        "in_stock_only": in_stock_only,
        "exclude_discontinued": True,
    }

    gemini_client = GeminiClientWrapper(api_key=api_key_input, model=selected_model)
    rag_engine = RAGEngine(data_manager=dm, vector_store=store, gemini_client=gemini_client)
    customer_360 = cached_customer_360(dm, customer_id)

    # Header
    st.title("EComKart shopping & product discovery assistant", anchor=False)
    st.caption(
        f"Catalog-grounded RAG powered by Google Gemini ({selected_model}) · "
        f"Active shopper: {customer_360['profile'].get('display_name', customer_id)} "
        f"({customer_360['profile'].get('segment', 'Guest')} tier)"
    )

    tab_chat, tab_c360, tab_catalog, tab_eval = st.tabs(
        [
            ":material/chat: Shopping assistant",
            ":material/person: Customer 360",
            ":material/search: Catalog explorer",
            ":material/analytics: Evaluation & governance",
        ],
        on_change="rerun",
    )

    # 1. Conversational Discovery Tab
    if tab_chat.open:
        with tab_chat:
            suggestions = {
                ":blue[:material/devices:] Electronics under $2500": "Show me electronics items under $2500 that are in stock",
                ":green[:material/compare:] Compare sports gear": "Compare premium sports gear options under $4000",
                ":orange[:material/card_giftcard:] Beauty gift bundle": "Suggest a beauty skincare gift bundle under $2000",
                ":violet[:material/tune:] Refine budget home picks": "Refine to budget home items under $1500",
            }

            if not st.session_state.messages:
                picked = st.pills("Try a discovery prompt:", list(suggestions.keys()), label_visibility="collapsed")
                if picked:
                    st.session_state.pending_prompt = suggestions[picked]
                    st.rerun()

            for msg in st.session_state.messages:
                avatar = ":material/smart_toy:" if msg["role"] == "assistant" else ":material/person:"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant" and msg.get("meta"):
                        meta = msg["meta"]
                        render_product_cards(meta.get("retrieved_items", []), "Retrieved catalog products")
                        with st.expander("Grounding audit & RAG trace", icon=":material/verified:"):
                            with st.container(horizontal=True):
                                st.metric("Model", meta.get("model_used", "-"), border=True)
                                st.metric("Citation accuracy", f"{meta.get('citation_accuracy', 0.0):.0%}", border=True)
                                st.metric("Latency", f"{meta.get('latency_ms', 0):.0f} ms", border=True)
                            st.write("**Valid citations:**", meta.get("citations", []))
                            st.write("**Applied metadata filters:**", meta.get("filters_applied", {}))
                            st.write("**Customer context injected:**", meta.get("customer_context", ""))

            user_prompt = st.chat_input("Describe what you're looking for (e.g. 'waterproof gear under $1500')...")
            active_prompt = user_prompt or st.session_state.pending_prompt
            if active_prompt:
                st.session_state.pending_prompt = None
                st.session_state.messages.append({"role": "user", "content": active_prompt})
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(active_prompt)

                with st.chat_message("assistant", avatar=":material/smart_toy:"):
                    stream_gen, meta = rag_engine.stream_query(
                        query=active_prompt,
                        customer_id=customer_id,
                        intent=intent_mode or "auto",
                        top_k=top_k,
                        ui_filters=ui_filters,
                        conversation_history=st.session_state.messages[:-1],
                        model_override=selected_model,
                    )
                    full_response = st.write_stream(stream_gen)
                    render_product_cards(meta.get("retrieved_items", []), "Retrieved catalog products")
                    if meta.get("cross_sell_items"):
                        render_product_cards(meta["cross_sell_items"], "Affinity cross-sell suggestions")

                    with st.expander("Grounding audit & RAG trace", icon=":material/verified:"):
                        with st.container(horizontal=True):
                            st.metric("Model", meta.get("model_used", "-"), border=True)
                            st.metric("Citation accuracy", f"{meta.get('citation_accuracy', 0.0):.0%}", border=True)
                            st.metric("Latency", f"{meta.get('latency_ms', 0):.0f} ms", border=True)
                        st.write("**Valid citations:**", meta.get("citations", []))
                        st.write("**Applied metadata filters:**", meta.get("filters_applied", {}))
                        if meta.get("guardrail_reason"):
                            st.caption(f"Fallback/guardrail note: {meta['guardrail_reason']}")

                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response, "meta": meta}
                )

    # 2. Customer 360 & Personalization Tab
    if tab_c360.open:
        with tab_c360:
            prof = customer_360["profile"]
            ords = customer_360["orders_summary"]
            sess = customer_360["sessions_summary"]

            with st.container(horizontal=True):
                st.metric("Segment", prof.get("segment", "Guest"), border=True)
                st.metric("Lifetime value", f"${prof.get('lifetime_value', 0.0):,.2f}", border=True)
                st.metric("Orders", f"{ords['total_orders']} ({ords['completed_orders']} completed)", border=True)
                st.metric("Session conv. rate", f"{sess['conversion_rate']:.0%}", border=True)

            col1, col2 = st.columns(2)
            with col1.container(border=True):
                st.subheader("Recent interaction sequence", anchor=False)
                if customer_360["recent_interactions"]:
                    st.dataframe(pd.DataFrame(customer_360["recent_interactions"]), hide_index=True, width="stretch")
                else:
                    st.caption("No interaction events recorded for this shopper.")

            with col2.container(border=True):
                st.subheader("Top affinity cross-sell signals", anchor=False)
                if customer_360["affinity_products"]:
                    aff_df = pd.DataFrame(customer_360["affinity_products"])[
                        ["product_id", "name", "category", "price", "composite_affinity", "co_purchase_lift"]
                    ]
                    st.dataframe(aff_df, hide_index=True, width="stretch")
                else:
                    st.caption("No precomputed affinity scores for this shopper.")

            with st.container(border=True):
                st.subheader("Order history", anchor=False)
                if ords.get("recent_orders"):
                    st.dataframe(pd.DataFrame(ords["recent_orders"]), hide_index=True, width="stretch")
                else:
                    st.caption("No historical orders found.")

    # 3. Catalog & Vector Search Explorer Tab
    if tab_catalog.open:
        with tab_catalog:
            with st.form("catalog_search_form", border=False):
                with st.container(horizontal=True):
                    search_q = st.text_input(
                        "Semantic catalog query",
                        value="durable outdoor sports gear",
                        label_visibility="collapsed",
                    )
                    submitted = st.form_submit_button("Search catalog", icon=":material/search:")

            results = store.search(
                query=search_q,
                top_k=9,
                category_filter=ui_filters["categories"] or None,
                subcategory_filter=ui_filters["subcategory"],
                max_price=ui_filters["max_price"],
                in_stock_only=ui_filters["in_stock_only"],
            )
            if results:
                res_df = pd.DataFrame(results)[
                    [
                        "product_id",
                        "name",
                        "brand",
                        "category",
                        "subcategory",
                        "price",
                        "stock_status",
                        "review_avg_rating",
                        "review_count",
                        "similarity_score",
                    ]
                ]
                st.dataframe(res_df, hide_index=True, width="stretch")
            else:
                st.warning("No catalog products match the current sidebar filters.", icon=":material/warning:")

    # 4. Evaluation & Pipeline Governance Tab
    if tab_eval.open:
        with tab_eval:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.subheader("50-query RAG evaluation & conversion alignment", anchor=False)
                st.caption(
                    "Evaluates grounded answer rate, citation accuracy, hallucination rate, task completion, "
                    "escalation handling, SLA compliance (<= 3000 ms), and orders.csv conversion outcomes."
                )
            with col_b:
                use_judge = st.toggle("Enable Gemini LLM-Judge (10-query sample)", value=False)
                if st.button("Run 50-query evaluation", type="primary", icon=":material/play_arrow:", width="stretch"):
                    with st.spinner("Running 50-query golden evaluation..."):
                        evaluator = PipelineEvaluator(rag_engine)
                        st.session_state.eval_result = evaluator.run_evaluation(
                            n_queries=50,
                            use_llm_judge=use_judge,
                            llm_judge_sample_size=10,
                        )

            if st.session_state.eval_result:
                summary = st.session_state.eval_result["summary"]
                eval_df = st.session_state.eval_result["results_df"]

                with st.container(horizontal=True):
                    st.metric("Grounded answer rate", f"{summary['grounded_answer_rate']:.0%}", border=True)
                    st.metric("Citation accuracy", f"{summary['citation_accuracy']:.0%}", border=True)
                    st.metric("Hallucination rate", f"{summary['hallucination_rate']:.0%}", border=True)
                    st.metric("Task completion", f"{summary['task_completion_rate']:.0%}", border=True)
                    st.metric("SLA compliance", f"{summary['sla_compliance_rate']:.0%}", border=True)
                    st.metric("Avg latency", f"{summary['avg_latency_ms']:.1f} ms", border=True)

                st.caption(
                    f"Judge mode: {summary['judge_mode']} · Escalation rate: {summary['escalation_rate']:.0%} · "
                    f"Converted shopper completion: {summary['converted_shopper_completion_rate']:.0%} vs "
                    f"Non-converted: {summary['non_converted_shopper_completion_rate']:.0%}"
                )
                st.dataframe(eval_df, hide_index=True, width="stretch")

            with st.container(border=True):
                st.subheader("Gemini foundation model selection & dataset EDA", anchor=False)
                model_rows = [
                    {"model": name, **info} for name, info in SUPPORTED_GEMINI_MODELS.items()
                ]
                st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch")
                eda = cached_eda_summary(dm)
                st.dataframe(pd.DataFrame(eda["tables"]), hide_index=True, width="stretch")


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        in_streamlit = get_script_run_ctx() is not None
    except Exception:
        in_streamlit = True

    if in_streamlit:
        main()
    else:
        import subprocess

        venv_py = os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe")
        py_exe = venv_py if os.path.exists(venv_py) else sys.executable
        subprocess.run(
            [py_exe, "-m", "streamlit", "run", os.path.abspath(__file__), "--browser.gatherUsageStats", "false"],
            check=False,
        )
