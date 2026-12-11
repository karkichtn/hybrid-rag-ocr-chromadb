"""End-to-end Hybrid RAG pipeline on an image-based PDF.

Steps implemented:
1. Extract text from image-based PDF using PyTesseract OCR (pdf2image + pytesseract).
2. Clean extracted text and filter strictly to the core topics included in the PDF.
3. Semantic chunking using SentenceTransformer sentence similarity breakpoints.
4. Compute dense embeddings using SentenceTransformer (all-MiniLM-L6-v2).
5. Store chunks and embeddings in a persistent ChromaDB vector database.
6. Hybrid Search RAG combining ChromaDB dense search + BM25Okapi sparse search via RRF.
7. Evaluate with 5 RAG evaluation methods: Precision@K, Recall@K, MRR, NDCG@K, Faithfulness.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb
import numpy as np
import pytesseract
from pdf2image import convert_from_path
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "OCR and Document Ingestion": (
        "ocr", "tesseract", "pytesseract", "pdf", "image", "raster", "dpi",
        "poppler", "pdftoppm", "glyph", "lstm", "cleaning", "hyphen",
        "boilerplate", "watermark", "topic", "whitespace", "unicode",
    ),
    "Semantic Chunking": (
        "chunk", "chunking", "semantic", "sentence", "cosine", "similarity",
        "breakpoint", "percentile", "threshold", "boundary", "token",
        "metadata", "segment", "window", "overlap",
    ),
    "Sentence Transformer Embeddings": (
        "embedding", "sentence transformer", "sbert", "minilm", "encoder",
        "bi-encoder", "vector", "dimension", "384", "normalize", "l2",
        "hypersphere", "paraphras", "lexical", "ms marco", "query",
    ),
    "Vector Databases and ChromaDB": (
        "vector database", "chromadb", "chroma", "hnsw", "ann", "nearest",
        "persistentclient", "sqlite", "collection", "upsert", "metadata",
        "distance", "index", "retrieval",
    ),
    "Hybrid RAG and Evaluation": (
        "hybrid", "rag", "bm25", "bm25okapi", "rrf", "reciprocal rank fusion",
        "dense", "sparse", "hallucination", "citation", "ground", "precision",
        "recall", "mrr", "ndcg", "faithfulness", "evaluation",
    ),
}


@dataclass
class PageText:
    page_num: int
    raw_text: str


@dataclass
class CleanedPage:
    page_num: int
    topic: str
    cleaned_text: str


@dataclass
class SemanticChunk:
    chunk_id: str
    page_num: int
    topic: str
    text: str


def verify_image_only_pdf(pdf_path: Path) -> tuple[int, int]:
    """Verify PDF page count and confirm there is no embedded text layer."""
    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    embedded_chars = sum(len((p.extract_text() or "").strip()) for p in reader.pages)
    return num_pages, embedded_chars


def extract_text_with_pytesseract(pdf_path: Path, dpi: int = 150) -> list[PageText]:
    """Step 1: Rasterize PDF pages and extract text via PyTesseract OCR."""
    images = convert_from_path(str(pdf_path), dpi=dpi)
    extracted: list[PageText] = []
    for idx, img in enumerate(images, start=1):
        text = pytesseract.image_to_string(img, lang="eng", config="--psm 6")
        extracted.append(PageText(page_num=idx, raw_text=text))
    return extracted


def _infer_topic(text: str) -> str:
    lower = text.lower()
    best_topic = "OCR and Document Ingestion"
    best_hits = -1
    for topic, kws in TOPIC_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    return best_topic


def clean_and_filter_topics(pages: Sequence[PageText]) -> tuple[list[CleanedPage], int]:
    """Step 2: Clean OCR artifacts and keep only sentences on the PDF's core topics."""
    all_keywords = {kw for kws in TOPIC_KEYWORDS.values() for kw in kws}
    cleaned_pages: list[CleanedPage] = []
    removed_lines = 0

    noise_patterns = [
        re.compile(r"^\s*ENTERPRISE\s+A[Il]\s*&\s*HYBRID\s+RAG\s+GUIDE.*$", re.IGNORECASE),
        re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE),
        re.compile(r"^\s*\[(?:Unrelated|Advertisement|Notice|Weather|Cafeteria|Parking|HR|Sports|Lost|Travel|IT|Event).*?\]\s*$", re.IGNORECASE),
        re.compile(r"^\s*Key Technical Takeaways:\s*$", re.IGNORECASE),
    ]

    for page in pages:
        # Repair hyphenated line breaks and normalize spaces
        text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", page.raw_text)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
        kept_lines: list[str] = []

        for ln in lines:
            if not ln:
                continue
            if any(pat.match(ln) for pat in noise_patterns):
                removed_lines += 1
                continue
            # Also drop bracketed off-topic notes even if OCR dropped a bracket
            if any(tag in ln.lower() for tag in (
                "cafeteria", "desk chair", "officemart", "fire drill",
                "sunny skies", "mango smoothies", "level b2", "annual leave",
                "table tennis", "blue umbrella", "domestic flights", "wi-fi drops",
                "photography contest",
            )):
                removed_lines += 1
                continue
            kept_lines.append(ln)

        joined = " ".join(kept_lines)
        # Split into sentences and keep those aligned with the PDF's topics
        sentences = re.split(r"(?<=[.!?])\s+", joined)
        topic_sentences: list[str] = []
        for sent in sentences:
            s_clean = sent.strip()
            if len(s_clean) < 20:
                continue
            s_lower = s_clean.lower()
            if any(kw in s_lower for kw in all_keywords) or len(topic_sentences) > 0:
                topic_sentences.append(s_clean)
            else:
                removed_lines += 1

        final_text = " ".join(topic_sentences).strip()
        topic = _infer_topic(final_text)
        cleaned_pages.append(CleanedPage(page_num=page.page_num, topic=topic, cleaned_text=final_text))

    return cleaned_pages, removed_lines


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def semantic_chunk_pages(
    cleaned_pages: Sequence[CleanedPage],
    embed_model: SentenceTransformer,
    percentile_threshold: float = 25.0,
    min_chars: int = 180,
    max_chars: int = 800,
) -> list[SemanticChunk]:
    """Step 3: Semantic chunking using consecutive sentence embedding similarity."""
    chunks: list[SemanticChunk] = []
    chunk_counter = 1

    for page in cleaned_pages:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", page.cleaned_text) if s.strip()]
        if not sentences:
            continue

        if len(sentences) == 1:
            chunks.append(
                SemanticChunk(
                    chunk_id=f"chunk_{chunk_counter:03d}",
                    page_num=page.page_num,
                    topic=page.topic,
                    text=sentences[0],
                )
            )
            chunk_counter += 1
            continue

        sent_embs = embed_model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        sims = [_cosine_sim(sent_embs[i], sent_embs[i + 1]) for i in range(len(sentences) - 1)]
        threshold = float(np.percentile(sims, percentile_threshold)) if sims else 0.0

        current_sents: list[str] = [sentences[0]]
        for i in range(1, len(sentences)):
            current_len = sum(len(s) for s in current_sents) + len(current_sents)
            sim = sims[i - 1]
            should_split = (sim <= threshold and current_len >= min_chars) or (
                current_len + len(sentences[i]) > max_chars and current_len >= min_chars
            )
            if should_split:
                chunks.append(
                    SemanticChunk(
                        chunk_id=f"chunk_{chunk_counter:03d}",
                        page_num=page.page_num,
                        topic=page.topic,
                        text=" ".join(current_sents),
                    )
                )
                chunk_counter += 1
                current_sents = [sentences[i]]
            else:
                current_sents.append(sentences[i])

        if current_sents:
            text_tail = " ".join(current_sents)
            if chunks and chunks[-1].page_num == page.page_num and len(text_tail) < min_chars:
                chunks[-1].text = f"{chunks[-1].text} {text_tail}"
            else:
                chunks.append(
                    SemanticChunk(
                        chunk_id=f"chunk_{chunk_counter:03d}",
                        page_num=page.page_num,
                        topic=page.topic,
                        text=text_tail,
                    )
                )
                chunk_counter += 1

    return chunks


def build_chromadb_vector_store(
    chunks: Sequence[SemanticChunk],
    embed_model: SentenceTransformer,
    db_path: Path,
    collection_name: str = "hybrid_rag_collection",
) -> tuple[chromadb.Collection, np.ndarray]:
    """Steps 4 & 5: Compute SentenceTransformer embeddings and store in ChromaDB."""
    texts = [c.text for c in chunks]
    embeddings = embed_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"page_num": c.page_num, "topic": c.topic} for c in chunks],
    )
    return collection, embeddings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRAGRetriever:
    """Step 6: Hybrid Search (ChromaDB Dense + BM25Okapi Sparse + RRF Fusion)."""

    def __init__(
        self,
        chunks: Sequence[SemanticChunk],
        collection: chromadb.Collection,
        embed_model: SentenceTransformer,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = list(chunks)
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}
        self.collection = collection
        self.embed_model = embed_model
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in self.chunks])

    def retrieve_dense(self, query: str, top_k: int = 5) -> list[tuple[SemanticChunk, float]]:
        q_emb = self.embed_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        res = self.collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=min(top_k, len(self.chunks)),
            include=["distances"],
        )
        ids = res["ids"][0]
        dists = res["distances"][0]
        return [(self.chunk_by_id[cid], 1.0 - float(dist)) for cid, dist in zip(ids, dists)]

    def retrieve_bm25(self, query: str, top_k: int = 5) -> list[tuple[SemanticChunk, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_idx]

    def retrieve_hybrid(self, query: str, top_k: int = 3, candidate_pool: int = 10) -> list[tuple[SemanticChunk, float]]:
        dense_res = self.retrieve_dense(query, top_k=candidate_pool)
        bm25_res = self.retrieve_bm25(query, top_k=candidate_pool)

        rrf_scores: dict[str, float] = {}
        for rank, (chunk, _) in enumerate(dense_res, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (chunk, _) in enumerate(bm25_res, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

        sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunk_by_id[cid], score) for cid, score in sorted_ids]


def generate_grounded_answer(
    query: str,
    retrieved: Sequence[tuple[SemanticChunk, float]],
    embed_model: SentenceTransformer,
    max_sentences: int = 3,
) -> str:
    """Synthesize a concise answer strictly grounded in retrieved chunks with citations."""
    candidate_sentences: list[tuple[str, int, str]] = []
    for chunk, _ in retrieved:
        for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
            s = sent.strip()
            if len(s) > 25:
                candidate_sentences.append((s, chunk.page_num, chunk.topic))

    if not candidate_sentences:
        return "No relevant context found."

    q_emb = embed_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    s_embs = embed_model.encode([c[0] for c in candidate_sentences], normalize_embeddings=True, show_progress_bar=False)
    scored = sorted(
        [(float(np.dot(q_emb, emb)), sent, pg, topic) for emb, (sent, pg, topic) in zip(s_embs, candidate_sentences)],
        key=lambda x: x[0],
        reverse=True,
    )
    selected = scored[:max_sentences]
    parts = [f"{sent} [Page {pg} | {topic}]" for _, sent, pg, topic in selected]
    return " ".join(parts)


@dataclass
class EvalCase:
    query: str
    relevant_pages: set[int]


def evaluate_five_methods(
    retriever: HybridRAGRetriever,
    embed_model: SentenceTransformer,
    eval_cases: Sequence[EvalCase],
    k: int = 3,
) -> dict[str, dict[str, float]]:
    """Step 7: Evaluate Dense, BM25, and Hybrid RAG using 5 evaluation methods.

    5 Evaluation Methods:
    1. Precision@K
    2. Recall@K
    3. MRR (Mean Reciprocal Rank)
    4. NDCG@K (Normalized Discounted Cumulative Gain)
    5. Faithfulness (Context-Answer Semantic Cosine Similarity)
    """
    methods = {
        "Dense (ChromaDB)": lambda q: retriever.retrieve_dense(q, top_k=k),
        "Sparse (BM25)": lambda q: retriever.retrieve_bm25(q, top_k=k),
        "Hybrid (RRF)": lambda q: retriever.retrieve_hybrid(q, top_k=k),
    }

    results: dict[str, dict[str, float]] = {}
    for name, fn in methods.items():
        precisions, recalls, mrrs, ndcgs, faithfulness_scores = [], [], [], [], []
        for case in eval_cases:
            retrieved = fn(case.query)
            rel_flags = [1 if c.page_num in case.relevant_pages else 0 for c, _ in retrieved]

            # 1. Precision@K
            precisions.append(sum(rel_flags) / k)

            # 2. Recall@K (unique relevant pages covered / total relevant pages)
            covered_pages = {c.page_num for c, _ in retrieved if c.page_num in case.relevant_pages}
            recalls.append(len(covered_pages) / len(case.relevant_pages))

            # 3. MRR
            rr = 0.0
            for idx, flag in enumerate(rel_flags, start=1):
                if flag == 1:
                    rr = 1.0 / idx
                    break
            mrrs.append(rr)

            # 4. NDCG@K (IDCG computed over total relevant chunks in corpus)
            dcg = sum(flag / math.log2(idx + 1) for idx, flag in enumerate(rel_flags, start=1))
            total_rel_chunks = sum(1 for c in retriever.chunks if c.page_num in case.relevant_pages)
            ideal_flags = [1] * min(total_rel_chunks, k) + [0] * max(0, k - min(total_rel_chunks, k))
            idcg = sum(flag / math.log2(idx + 1) for idx, flag in enumerate(ideal_flags, start=1))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

            # 5. Faithfulness (Answer vs Retrieved Context cosine similarity)
            answer = generate_grounded_answer(case.query, retrieved, embed_model)
            context_text = " ".join(c.text for c, _ in retrieved)
            embs = embed_model.encode([answer, context_text], normalize_embeddings=True, show_progress_bar=False)
            faithfulness_scores.append(float(np.dot(embs[0], embs[1])))

        results[name] = {
            f"Precision@{k}": float(np.mean(precisions)),
            f"Recall@{k}": float(np.mean(recalls)),
            "MRR": float(np.mean(mrrs)),
            f"NDCG@{k}": float(np.mean(ndcgs)),
            "Faithfulness": float(np.mean(faithfulness_scores)),
        }

    return results
