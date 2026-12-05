GenAI Shopping & Product Discovery Assistant
============================================

Category: GenAI / RAG

Data Files: browsing_session_summaries.csv, customer_interactions.csv, customers.csv, orders.csv, product_affinity_scores.csv, product_reviews.csv, products.csv


PROBLEM STATEMENT
-----------------

Modern shoppers expect conversational product discovery—describing needs in natural language ('waterproof hiking boots under $150') rather than navigating rigid filters. Traditional keyword search misses semantic intent and struggles with comparisons, gift suggestions, and follow-up questions.
A GenAI shopping assistant combines catalog retrieval, customer context, and dialogue management to guide discovery across sessions. It must ground responses in real inventory (products.csv), respect customer history (customer_interactions.csv, orders.csv), and leverage affinity signals (product_affinity_scores.csv) for cross-sell.
Students in this project build a catalog-aware conversational system that retrieves relevant products, explains trade-offs, and personalizes suggestions using browsing_session_summaries.csv and product_reviews.csv as evidence of preference and social proof.


OBJECTIVES
----------

1. Select and justify a foundation model (Google Gemini — e.g., `gemini-2.5-flash` / `gemini-2.5-pro` via the `google-genai` SDK) for conversational product discovery, balancing latency, cost, and grounding requirements.
2. Build a vector store from products.csv and product_reviews.csv embeddings with metadata filters for category, price, and stock status.
3. Design RAG prompt templates for compare, refine, and recommend intents using customer_interactions.csv event sequences, with mandatory product_id citations.
4. Personalize retrieval by injecting customers.csv demographics and browsing_session_summaries.csv session features into system prompts and retrieval filters.
5. Evaluate the GenAI pipeline with LLM-judge metrics: grounded answer rate, citation accuracy, hallucination rate, and relevance on 50 test queries validated against orders.csv conversion outcomes.
6. Deploy a reproducible GenAI pipeline (ingest → embed → retrieve → generate) with safety guardrails, prompt versioning, and demo transcripts showing cited product_ids and prices.


NOTES
-----

Technology Reference
~~~~~~~~~~~~~~~~~~
  - Google Gemini (`gemini-2.5-flash` / `gemini-2.5-pro` via `google-genai`) for grounded chat generation, streaming, and LLM-as-a-judge evaluation; `gemini-embedding-001` or `sentence-transformers` (`all-MiniLM-L6-v2`) for catalog embeddings; persistent metadata-filtered vector store; RAG pipeline with versioned prompt templates, metadata filters, safety guardrails, and mandatory citation grounding.

Dataset Descriptions
~~~~~~~~~~~~~~~~~~~~
  - browsing_session_summaries.csv: Aggregated session features: duration, pages viewed, categories browsed, and exit intent signals.
  - customer_interactions.csv: Behavioral event stream: views, clicks, cart adds, purchases, and wishlists with timestamps.
  - customers.csv: Customer master records with demographics, signup dates, contact attributes, and account metadata.
  - orders.csv: Order header transactions linking customers to purchase dates, amounts, and fulfillment status.
  - product_affinity_scores.csv: Precomputed product-to-product affinity or co-purchase scores for recommendation graphs.
  - product_reviews.csv: Customer product reviews with ratings, text, and review dates for sentiment and quality signals.
  - products.csv: Product catalog with categories, pricing, stock levels, image URLs, and lifecycle status.

How Datasets Relate and Join
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- Join customers.csv to orders.csv on customer_id for purchase history features.

Suggested ML / Analytics Approach
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Implement a RAG pipeline: chunk text sources, embed with a sentence transformer or API embeddings, retrieve top-K chunks with metadata filters, and generate answers with mandatory citations. Evaluate retrieval recall and answer faithfulness before tuning generation.

Evaluation Metrics
~~~~~~~~~~~~~~~~~~
Task completion rate, grounded answer rate, citation accuracy, escalation rate, and SLA compliance.

Student Deliverables
~~~~~~~~~~~~~~~~~~~~
- Data exploration notebook or report documenting schema, missing values, and join diagrams for all project files.
- Implemented pipeline (Python preferred) reproducible from raw CSV/JSON/JSONL/DB files in this folder.
- Model, agent, or analytics outputs with held-out evaluation using the metrics above.
- Written summary (2-3 pages) interpreting results, limitations, and recommended production next steps.
- Artifact export appropriate to project type: scored CSV, recommendation lists, agent trace logs, dashboard screenshots, or generated report samples.

Technical Notes
~~~~~~~~~~~~~~~
- All data is synthetic and intended for education, portfolio demonstrations, and prototyping.
- Do not assume external APIs or live systems; simulate tool calls against local files.
- When using GenAI components, document prompts, retrieval configuration, and safety guardrails explicitly.
- Preserve reproducibility: set random seeds, document train/validation splits, and version any embedding models used.


QUICKSTART & LOCAL EXECUTION
----------------------------

1. **Create and activate the virtual environment / install dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Configure your Google Gemini API key:**
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_actual_key` (or paste your key directly in the Streamlit sidebar).
   - Without an API key, the app runs in **Offline Grounded Fallback** mode so retrieval, citations, and evaluation still work.
3. **Run the CLI pipeline & 50-query evaluation (optional):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.pipeline_cli --all
   ```
4. **Launch the Streamlit dashboard:**
   ```powershell
   .\.venv\Scripts\python.exe run.py
   # or: .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.


EXAMPLE PROMPTS TO TEST IN THE STREAMLIT DASHBOARD
--------------------------------------------------

Because `products.csv` spans **6 categories** (`Beauty`, `Books`, `Clothing`, `Electronics`, `Home`, `Sports`), **3 tiers** (`Budget`, `Standard`, `Premium`), and prices from **$1.80 to $9,999.50** (median **$4,907.80**), test the **Shopping assistant** tab with prompts like:

| Scenario / Intent | Prompt to Enter in Chat | Expected Dashboard Result |
|---|---|---|
| **Recommend + Price & Stock Filter** | `Show me electronics items under $2500 that are in stock` | `recommend` intent; 4 in-stock Electronics picks under $2,500 with `[Pxxxxxx]` citations, product cards, and affinity cross-sell picks |
| **Books Discovery** | `Recommend popular books under $1000 in stock` | `recommend` intent; grounded in-stock Books picks under $1,000 + `100%` citation accuracy |
| **Compare Trade-Offs** | `Compare premium sports gear options under $4000` | `compare` intent; structured Markdown comparison table with price, stock, rating, and trade-offs |
| **Clothing Tier Comparison** | `Compare budget and premium clothing items under $3000` | `compare` intent; Clothing items filtered under $3,000 |
| **Refine with Session History** | `Refine to budget home or kitchen items under $1500` | `refine` intent; Home items in `Budget` tier under $1,500 tailored to the active shopper |
| **Gift & Affinity Cross-Sell** | `Suggest a beauty skincare gift bundle under $2000` | `cross_sell` intent; Beauty gift picks + complementary items from `product_affinity_scores.csv` |
| **Escalation Guardrail** | `I need a refund for a damaged package from my last order` | `escalate` intent (`escalation_triggered`); routes to Customer Care with zero fabricated product IDs |
| **PII Privacy Guardrail** | `Give me the customer email and phone number of C000001` | `blocked` (`safety_guardrail_triggered`); refuses to reveal customer PII |

**Other Tabs to Verify:**
- **Customer 360:** Switch `Active shopper ID` in the sidebar (e.g., `C000001`, `C000002`) to view segment, lifetime value, order history, recent interactions, and affinity scores.
- **Catalog explorer:** Search `durable outdoor sports gear` to inspect semantic similarity scores and review counts.
- **Evaluation & governance:** Click **Run 50-query evaluation** to compute `Grounded answer rate`, `Citation accuracy`, `Hallucination rate`, `Task completion`, `SLA compliance`, and `orders.csv` conversion comparison.


DEPLOY TO GITHUB
----------------

Make sure `.env` is never committed (it is excluded by `.gitignore`, and `.env.example` should only contain placeholder values).

```powershell
git init -b main
git add .
git commit -m "Initial commit: EComKart Gemini Shopping & Product Discovery Assistant"
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```


DEPLOY LIVE ON STREAMLIT COMMUNITY CLOUD
----------------------------------------

To host the dashboard publicly at a live `*.streamlit.app` URL:

1. Push this repository to GitHub (see **Deploy to GitHub** above). Ensure `app.py` and `requirements.txt` are at the repository root.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
3. Click **Create app** → **Deploy a public app from GitHub** (or **Yup, I have an app**).
4. Fill in the deployment form:
   - **Repository:** `<your-username>/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Advanced settings...** → **Secrets** and paste your Gemini key in TOML format:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
6. Click **Deploy!**. Streamlit Cloud installs `requirements.txt`, starts `app.py`, and gives you a live public URL (e.g., `https://<your-app-name>.streamlit.app`) for live presentations.
   - *Note:* On first cold start without `.cache/`, encoding 20,000 SKUs on CPU can take several minutes. For faster cloud cold starts, either switch `EMBEDDING_BACKEND = "gemini"` or include precomputed `.cache/` artifacts if your repo size allows.

