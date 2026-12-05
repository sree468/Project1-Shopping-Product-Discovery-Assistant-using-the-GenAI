"""Metadata-filtered vector store with persistent disk caching and dual embedding support."""

import hashlib
import os
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, LOCAL_EMBEDDING_MODEL

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class CatalogVectorStore:
    """Dense vector index over enriched products.csv + product_reviews.csv with metadata filtering."""

    def __init__(
        self,
        embedding_backend: str = "local",
        local_model_name: str = LOCAL_EMBEDDING_MODEL,
        cache_dir: str = CACHE_DIR,
        gemini_client: Any = None,
    ):
        self.embedding_backend = embedding_backend
        self.local_model_name = local_model_name
        self.cache_dir = cache_dir
        self.gemini_client = gemini_client
        self._st_model: "SentenceTransformer | None" = None
        self.embeddings: np.ndarray | None = None
        self.catalog_df: pd.DataFrame | None = None
        self.metadata: list[dict[str, Any]] = []
        self._id_to_idx: dict[str, int] = {}

    def _get_st_model(self) -> "SentenceTransformer":
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(self.local_model_name, local_files_only=True)
            except Exception:
                self._st_model = SentenceTransformer(self.local_model_name)
        return self._st_model

    @staticmethod
    def _build_corpus(df: pd.DataFrame) -> list[str]:
        texts = []
        for row in df.itertuples(index=False):
            texts.append(
                f"{row.name} | Brand: {row.brand} | Category: {row.category} ({row.subcategory}) | "
                f"Price: ${row.price:.2f} | Rating: {row.review_avg_rating:.1f}/5 | "
                f"Stock: {row.stock_status} ({row.status}) | "
                f"Details: {row.description} | Reviews: {row.social_proof}"
            )
        return texts

    def _cache_paths(self, n_rows: int, signature: str) -> tuple[str, str]:
        os.makedirs(self.cache_dir, exist_ok=True)
        tag = f"{self.embedding_backend}_{n_rows}_{signature[:10]}"
        return (
            os.path.join(self.cache_dir, f"embeddings_{tag}.npy"),
            os.path.join(self.cache_dir, f"metadata_{tag}.pkl"),
        )

    def index_catalog(self, enriched_df: pd.DataFrame, force_rebuild: bool = False) -> None:
        """Indexes catalog records into normalized dense embeddings with disk cache reuse."""
        self.catalog_df = enriched_df.copy().reset_index(drop=True)
        sig_src = "|".join(self.catalog_df["product_id"].astype(str).head(50).tolist()) + f"|{len(self.catalog_df)}"
        sig = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()
        emb_path, meta_path = self._cache_paths(len(self.catalog_df), sig)

        if not force_rebuild and os.path.exists(emb_path) and os.path.exists(meta_path):
            try:
                self.embeddings = np.load(emb_path)
                with open(meta_path, "rb") as f:
                    self.metadata = pickle.load(f)
                self._id_to_idx = {str(m["product_id"]): i for i, m in enumerate(self.metadata)}
                return
            except Exception:
                pass

        self.metadata = self.catalog_df.to_dict(orient="records")
        self._id_to_idx = {str(m["product_id"]): i for i, m in enumerate(self.metadata)}
        corpus = self._build_corpus(self.catalog_df)

        if self.embedding_backend == "gemini" and self.gemini_client and self.gemini_client.is_configured:
            raw = np.asarray(self.gemini_client.embed_texts(corpus), dtype=np.float32)
        else:
            model = self._get_st_model()
            raw = model.encode(corpus, batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.embeddings = raw / norms

        np.save(emb_path, self.embeddings)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def _encode_query(self, query: str) -> np.ndarray:
        if self.embedding_backend == "gemini" and self.gemini_client and self.gemini_client.is_configured:
            vec = np.asarray(self.gemini_client.embed_texts([query])[0], dtype=np.float32)
        else:
            vec = self._get_st_model().encode([query], show_progress_bar=False, convert_to_numpy=True)[0].astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / (norm if norm > 0 else 1.0)

    def get_by_ids(self, product_ids: list[str]) -> list[dict[str, Any]]:
        results = []
        for pid in product_ids:
            idx = self._id_to_idx.get(str(pid))
            if idx is not None:
                results.append(self.metadata[idx].copy())
        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        category_filter: str | list[str] | None = None,
        subcategory_filter: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        min_rating: float | None = None,
        in_stock_only: bool = False,
        exclude_discontinued: bool = True,
        affinity_boost: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Performs vectorized metadata filtering + cosine similarity + optional affinity re-ranking."""
        if self.embeddings is None or self.catalog_df is None or len(self.metadata) == 0:
            return []

        df = self.catalog_df
        mask = np.ones(len(df), dtype=bool)

        if category_filter:
            if isinstance(category_filter, str):
                cats = {category_filter.lower()}
            else:
                cats = {c.lower() for c in category_filter if c}
            if cats:
                mask &= df["category"].str.lower().isin(cats).to_numpy()

        if subcategory_filter:
            mask &= (df["subcategory"].str.lower() == subcategory_filter.lower()).to_numpy()

        if min_price is not None:
            mask &= (df["price"] >= float(min_price)).to_numpy()

        if max_price is not None:
            mask &= (df["price"] <= float(max_price)).to_numpy()

        if min_rating is not None:
            mask &= (df["review_avg_rating"] >= float(min_rating)).to_numpy()

        if in_stock_only:
            mask &= (df["stock"] > 0).to_numpy()

        if exclude_discontinued:
            mask &= (df["status"].str.lower() != "discontinued").to_numpy()

        valid_indices = np.flatnonzero(mask)
        if len(valid_indices) == 0:
            return []

        q_vec = self._encode_query(query)
        sim_scores = self.embeddings[valid_indices] @ q_vec

        # Optional lightweight personalization boost from product_affinity_scores.csv
        final_scores = sim_scores.copy()
        if affinity_boost:
            for pos, idx in enumerate(valid_indices):
                pid = str(self.metadata[idx]["product_id"])
                if pid in affinity_boost:
                    final_scores[pos] += 0.12 * float(affinity_boost[pid])

        order = np.argsort(final_scores)[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for pos in order:
            idx = int(valid_indices[pos])
            item = self.metadata[idx].copy()
            item["similarity_score"] = round(float(sim_scores[pos]), 4)
            item["final_score"] = round(float(final_scores[pos]), 4)
            results.append(item)
        return results
