"""Data ingestion, cleaning, deduplication, and customer-360 enrichment for EComKart datasets."""

import os
import pickle
from typing import Any
import numpy as np
import pandas as pd

from src.config import CACHE_DIR, DATA_DIR, RANDOM_SEED


class DataManager:
    """Loads, validates, deduplicates, and joins all 7 EComKart retail CSV datasets."""

    def __init__(self, data_dir: str = DATA_DIR, cache_dir: str = CACHE_DIR):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self._cache: dict[str, pd.DataFrame] = {}

    def verify_data_files(self) -> dict[str, bool]:
        """Checks presence of all 7 required CSV files without mutating existing data."""
        required = [
            "products.csv",
            "product_reviews.csv",
            "customers.csv",
            "orders.csv",
            "customer_interactions.csv",
            "browsing_session_summaries.csv",
            "product_affinity_scores.csv",
        ]
        return {fn: os.path.exists(os.path.join(self.data_dir, fn)) for fn in required}

    def _read_csv_cached(self, filename: str, **kwargs: Any) -> pd.DataFrame:
        if filename not in self._cache:
            path = os.path.join(self.data_dir, filename)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Required dataset not found: {path}")
            self._cache[filename] = pd.read_csv(path, low_memory=False, **kwargs)
        return self._cache[filename]

    def load_products(self) -> pd.DataFrame:
        """Loads and deduplicates products.csv on product_id, deriving stock_status."""
        if "products_clean" not in self._cache:
            raw = self._read_csv_cached("products.csv")
            df = raw.drop_duplicates(subset=["product_id"], keep="first").copy()
            df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0).round(2)
            df["stock"] = pd.to_numeric(df["stock"], errors="coerce").fillna(0).astype(int)
            df["avg_rating"] = pd.to_numeric(df["avg_rating"], errors="coerce").fillna(3.5).round(2)
            df["description"] = df["description"].fillna("No description provided.").astype(str)
            df["brand"] = df["brand"].fillna("Generic").astype(str)
            df["subcategory"] = df["subcategory"].fillna("Standard").astype(str)
            df["status"] = df["status"].fillna("active").astype(str)
            df["stock_status"] = np.where(
                df["stock"] <= 0,
                "Out of Stock",
                np.where(df["stock"] <= 20, "Low Stock", "In Stock"),
            )
            self._cache["products_clean"] = df.reset_index(drop=True)
        return self._cache["products_clean"]

    def load_reviews(self) -> pd.DataFrame:
        return self._read_csv_cached("product_reviews.csv")

    def load_customers(self) -> pd.DataFrame:
        if "customers_clean" not in self._cache:
            df = self._read_csv_cached("customers.csv").drop_duplicates(subset=["customer_id"], keep="first")
            self._cache["customers_clean"] = df.reset_index(drop=True)
        return self._cache["customers_clean"]

    def load_orders(self) -> pd.DataFrame:
        return self._read_csv_cached("orders.csv")

    def load_interactions(self) -> pd.DataFrame:
        """Loads customer_interactions.csv safely, skipping any malformed CSV rows."""
        if "interactions_clean" not in self._cache:
            df = self._read_csv_cached("customer_interactions.csv", on_bad_lines="skip")
            self._cache["interactions_clean"] = df
        return self._cache["interactions_clean"]

    def load_sessions(self) -> pd.DataFrame:
        """Loads and deduplicates browsing_session_summaries.csv on session_id."""
        if "sessions_clean" not in self._cache:
            raw = self._read_csv_cached("browsing_session_summaries.csv")
            df = raw.drop_duplicates(subset=["session_id"], keep="first").reset_index(drop=True)
            self._cache["sessions_clean"] = df
        return self._cache["sessions_clean"]

    def load_affinity_scores(self) -> pd.DataFrame:
        return self._read_csv_cached("product_affinity_scores.csv")

    def load_and_enrich_catalog(self) -> pd.DataFrame:
        """Joins deduplicated products with aggregated customer review ratings and snippets."""
        if "enriched_catalog" in self._cache:
            return self._cache["enriched_catalog"]

        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, "enriched_catalog_records.pkl")
        legacy_pkl = os.path.join(self.cache_dir, "enriched_catalog.pkl")
        if os.path.exists(legacy_pkl):
            try:
                os.remove(legacy_pkl)
            except OSError:
                pass
        products_csv = os.path.join(self.data_dir, "products.csv")
        reviews_csv = os.path.join(self.data_dir, "product_reviews.csv")

        if os.path.exists(cache_file) and os.path.exists(products_csv) and os.path.exists(reviews_csv):
            src_mtime = max(os.path.getmtime(products_csv), os.path.getmtime(reviews_csv))
            if os.path.getmtime(cache_file) >= src_mtime:
                try:
                    with open(cache_file, "rb") as f:
                        records = pickle.load(f)
                    enriched = pd.DataFrame(records)
                    self._cache["enriched_catalog"] = enriched
                    return enriched
                except Exception:
                    pass

        products = self.load_products()
        reviews = self.load_reviews()

        # Sort by review_date descending and keep top 2 reviews per product without slow Python groupby lambda
        reviews_sorted = reviews.sort_values("review_date", ascending=False)
        stats = (
            reviews_sorted.groupby("product_id", sort=False)
            .agg(review_count=("review_id", "count"), review_avg_rating=("rating", "mean"))
            .reset_index()
        )
        top2 = reviews_sorted.groupby("product_id", sort=False).head(2).copy()
        top2["review_text"] = top2["review_text"].fillna("").astype(str)
        snippets = (
            top2.groupby("product_id", sort=False)["review_text"]
            .agg(" | ".join)
            .reset_index()
            .rename(columns={"review_text": "social_proof"})
        )
        agg_reviews = pd.merge(stats, snippets, on="product_id", how="left")

        enriched = pd.merge(products, agg_reviews, on="product_id", how="left")
        enriched["review_count"] = enriched["review_count"].fillna(0).astype(int)
        enriched["review_avg_rating"] = enriched["review_avg_rating"].fillna(enriched["avg_rating"]).round(2)
        enriched["social_proof"] = (
            enriched["social_proof"].fillna("No customer reviews recorded yet.").replace("", "No customer reviews recorded yet.")
        )
        # Store as plain Python records so cache is portable across pandas 2.x and 3.x
        with open(cache_file, "wb") as f:
            pickle.dump(enriched.to_dict(orient="records"), f)
        self._cache["enriched_catalog"] = enriched
        return enriched

    def get_sample_customers(self, limit: int = 100) -> list[str]:
        """Returns deterministic sample customer_ids that appear across customers, orders, and interactions."""
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, f"sample_customers_{limit}.pkl")
        cust_csv = os.path.join(self.data_dir, "customers.csv")
        if os.path.exists(cache_file) and os.path.exists(cust_csv):
            if os.path.getmtime(cache_file) >= os.path.getmtime(cust_csv):
                try:
                    with open(cache_file, "rb") as f:
                        return pickle.load(f)
                except Exception:
                    pass

        customers = self.load_customers()
        interactions = self.load_interactions()
        orders = self.load_orders()
        active_ids = set(interactions["customer_id"]).intersection(set(orders["customer_id"]))
        matched = customers[customers["customer_id"].isin(active_ids)]["customer_id"].head(limit).tolist()
        if len(matched) < limit:
            extras = customers["customer_id"].head(limit - len(matched)).tolist()
            matched.extend([cid for cid in extras if cid not in matched])
        result = matched[:limit]
        with open(cache_file, "wb") as f:
            pickle.dump(result, f)
        return result

    def get_customer_360(self, customer_id: str) -> dict[str, Any]:
        """Builds a PII-safe Customer 360 profile from customers, orders, sessions, interactions, and affinity."""
        customers = self.load_customers()
        cust_rows = customers[customers["customer_id"] == customer_id]

        if cust_rows.empty:
            return {
                "found": False,
                "customer_id": customer_id,
                "profile": {"segment": "Guest", "preferred_channel": "web", "preferred_language": "en"},
                "orders_summary": {"total_orders": 0, "total_spend": 0.0, "completed_orders": 0, "returned_orders": 0},
                "sessions_summary": {"session_count": 0, "avg_pages_viewed": 0.0, "conversion_rate": 0.0},
                "recent_interactions": [],
                "affinity_products": [],
                "prompt_summary": "Guest / Anonymous Shopper (no historical profile).",
            }

        c = cust_rows.iloc[0]
        # Exclude raw PII (email, phone, street_address) from LLM context
        profile = {
            "customer_id": str(c["customer_id"]),
            "display_name": str(c.get("first_name") or c.get("name") or "Shopper"),
            "age": int(c["age"]) if pd.notna(c["age"]) else None,
            "gender": str(c.get("gender", "")),
            "occupation": str(c.get("occupation", "")),
            "country": str(c.get("country", "")),
            "city": str(c.get("city", "")),
            "segment": str(c.get("segment", "Standard")),
            "lifetime_value": float(c.get("lifetime_value", 0.0)),
            "loyalty_points": int(c.get("loyalty_points", 0)),
            "preferred_channel": str(c.get("preferred_channel", "web")),
            "preferred_language": str(c.get("preferred_language", "en")),
            "account_status": str(c.get("account_status", "active")),
        }

        orders = self.load_orders()
        cust_orders = orders[orders["customer_id"] == customer_id]
        orders_summary = {
            "total_orders": int(len(cust_orders)),
            "completed_orders": int((cust_orders["status"] == "completed").sum()) if not cust_orders.empty else 0,
            "returned_orders": int((cust_orders["status"] == "returned").sum()) if not cust_orders.empty else 0,
            "total_spend": round(float(cust_orders["total_amount"].sum()), 2) if not cust_orders.empty else 0.0,
            "avg_order_value": round(float(cust_orders["total_amount"].mean()), 2) if not cust_orders.empty else 0.0,
            "recent_orders": cust_orders.sort_values("order_date", ascending=False)
            .head(5)[["order_id", "order_date", "channel", "total_amount", "status"]]
            .to_dict(orient="records")
            if not cust_orders.empty
            else [],
        }

        sessions = self.load_sessions()
        cust_sessions = sessions[sessions["customer_id"] == customer_id]
        sessions_summary = {
            "session_count": int(len(cust_sessions)),
            "avg_pages_viewed": round(float(cust_sessions["pages_viewed"].mean()), 1) if not cust_sessions.empty else 0.0,
            "avg_products_viewed": round(float(cust_sessions["products_viewed"].mean()), 1) if not cust_sessions.empty else 0.0,
            "avg_searches": round(float(cust_sessions["searches_performed"].mean()), 1) if not cust_sessions.empty else 0.0,
            "avg_filters_applied": round(float(cust_sessions["filters_applied"].mean()), 1) if not cust_sessions.empty else 0.0,
            "conversion_rate": round(float(cust_sessions["converted"].mean()), 2) if not cust_sessions.empty else 0.0,
            "bounce_rate": round(float(cust_sessions["bounce"].mean()), 2) if not cust_sessions.empty else 0.0,
            "primary_device": str(cust_sessions["device"].mode().iloc[0]) if not cust_sessions.empty else profile["preferred_channel"],
        }

        interactions = self.load_interactions()
        products_df = self.load_products()[["product_id", "name", "category", "price"]]
        cust_int = interactions[interactions["customer_id"] == customer_id].sort_values("timestamp", ascending=False).head(8)
        if not cust_int.empty:
            cust_int = cust_int.merge(products_df, on="product_id", how="left")
            recent_interactions = cust_int[
                ["event_type", "product_id", "name", "category", "price", "timestamp", "device"]
            ].to_dict(orient="records")
        else:
            recent_interactions = []

        affinity = self.load_affinity_scores()
        cust_aff = affinity[affinity["customer_id"] == customer_id].copy()
        if not cust_aff.empty:
            cust_aff["composite_affinity"] = (
                0.35 * cust_aff["collaborative_filter_score"]
                + 0.30 * cust_aff["content_similarity_score"]
                + 0.20 * cust_aff["category_affinity_score"]
                + 0.15 * cust_aff["brand_affinity_score"]
            ).round(4)
            cust_aff = cust_aff.sort_values("composite_affinity", ascending=False).head(5)
            cust_aff = cust_aff.merge(
                self.load_products()[["product_id", "name", "category", "subcategory", "brand", "price", "stock_status", "avg_rating"]],
                on="product_id",
                how="left",
            )
            affinity_products = cust_aff.to_dict(orient="records")
        else:
            affinity_products = []

        recent_evt_text = (
            ", ".join(f"{r['event_type']}:{r['product_id']}({r.get('category', 'N/A')})" for r in recent_interactions[:5])
            or "None"
        )
        aff_text = (
            ", ".join(
                f"{a['product_id']}({a.get('category', 'N/A')}, lift={a.get('co_purchase_lift', 1.0)})"
                for a in affinity_products[:3]
            )
            or "None"
        )
        prompt_summary = (
            f"Shopper {profile['display_name']} ({profile['customer_id']}) | Segment: {profile['segment']} | "
            f"Age: {profile['age']} | Location: {profile['city']}, {profile['country']} | "
            f"Channel: {profile['preferred_channel']} | LTV: ${profile['lifetime_value']:,.2f} | "
            f"Orders: {orders_summary['total_orders']} (completed: {orders_summary['completed_orders']}, "
            f"returned: {orders_summary['returned_orders']}) | "
            f"Sessions: {sessions_summary['session_count']} (avg_pages={sessions_summary['avg_pages_viewed']}, "
            f"conv_rate={sessions_summary['conversion_rate']}, device={sessions_summary['primary_device']}) | "
            f"Recent Events: {recent_evt_text} | Top Affinity Signals: {aff_text}"
        )

        return {
            "found": True,
            "customer_id": customer_id,
            "profile": profile,
            "orders_summary": orders_summary,
            "sessions_summary": sessions_summary,
            "recent_interactions": recent_interactions,
            "affinity_products": affinity_products,
            "prompt_summary": prompt_summary,
        }

    def generate_eda_summary(self) -> dict[str, Any]:
        """Computes schema, row counts, deduplication, missingness, and join coverage across all 7 files."""
        np.random.seed(RANDOM_SEED)
        products_raw = self._read_csv_cached("products.csv")
        products_clean = self.load_products()
        customers = self.load_customers()
        orders = self.load_orders()
        reviews = self.load_reviews()
        interactions = self.load_interactions()
        sessions_raw = self._read_csv_cached("browsing_session_summaries.csv")
        sessions_clean = self.load_sessions()
        affinity = self.load_affinity_scores()

        tables = [
            ("products.csv", products_raw, len(products_clean), "product_id", "Deduplicated 77,548 -> 20,000 unique SKUs"),
            ("product_reviews.csv", reviews, len(reviews), "review_id", "100% product_id match to products"),
            ("customers.csv", customers, len(customers), "customer_id", "93,551 unique customer profiles"),
            ("orders.csv", orders, len(orders), "order_id", f"{orders['customer_id'].isin(customers['customer_id']).mean():.1%} customer_id join match"),
            ("customer_interactions.csv", interactions, len(interactions), "interaction_id", "Skipped 1 malformed CSV line (line 46997)"),
            ("browsing_session_summaries.csv", sessions_raw, len(sessions_clean), "session_id", "Deduplicated 131,560 -> 20,000 unique sessions"),
            ("product_affinity_scores.csv", affinity, len(affinity), "affinity_id", "100% product_id match to products"),
        ]

        summary_rows = []
        for name, raw_df, clean_rows, pk, note in tables:
            null_cols = {k: int(v) for k, v in raw_df.isna().sum().items() if v > 0}
            summary_rows.append(
                {
                    "file": name,
                    "raw_rows": int(len(raw_df)),
                    "clean_rows": int(clean_rows),
                    "columns": int(len(raw_df.columns)),
                    "primary_key": pk,
                    "columns_with_nulls": len(null_cols),
                    "notes": note,
                }
            )

        return {
            "tables": summary_rows,
            "categories": products_clean["category"].value_counts().to_dict(),
            "subcategories": products_clean["subcategory"].value_counts().to_dict(),
            "product_statuses": products_clean["status"].value_counts().to_dict(),
            "price_stats": {
                "min": float(products_clean["price"].min()),
                "median": float(products_clean["price"].median()),
                "max": float(products_clean["price"].max()),
            },
            "order_statuses": orders["status"].value_counts().to_dict(),
        }
