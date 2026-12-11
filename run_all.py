"""Run the full Hybrid RAG pipeline, capture terminal output, and generate the report."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

from sentence_transformers import SentenceTransformer

import generate_pdf
from rag_pipeline import (
    EvalCase,
    HybridRAGRetriever,
    build_chromadb_vector_store,
    clean_and_filter_topics,
    evaluate_five_methods,
    extract_text_with_pytesseract,
    generate_grounded_answer,
    semantic_chunk_pages,
    verify_image_only_pdf,
)
from report_builder import build_output_document, render_terminal_screenshots

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "enterprise_ai_rag_guide.pdf"
CHROMA_DIR = BASE_DIR / "chroma_db"
OUTPUT_DIR = BASE_DIR / "outputs"
SCREENSHOTS_DIR = OUTPUT_DIR / "screenshots"
TERMINAL_LOG_PATH = OUTPUT_DIR / "terminal_output.txt"
DOCX_REPORT_PATH = OUTPUT_DIR / "RAG_Hybrid_Output_Report.docx"
PDF_REPORT_PATH = OUTPUT_DIR / "RAG_Hybrid_Output_Report.pdf"


def run_pipeline() -> tuple[dict[str, dict[str, float]], dict[str, str | int]]:
    print("=" * 84)
    print("STEP 0: RUN INFO & IMAGE-BASED PDF CHECK")
    print("=" * 84)

    if not PDF_PATH.exists():
        generate_pdf.main()

    num_pages, embedded_chars = verify_image_only_pdf(PDF_PATH)
    print(f"File: {PDF_PATH.name} | Pages: {num_pages} | Embedded text chars: {embedded_chars}")
    print("Embedding Model: sentence-transformers/all-MiniLM-L6-v2 | Vector DB: ChromaDB")

    print("\n[STEP 1] Load & Extract Text from Image-Based PDF (PyTesseract OCR)...")
    raw_pages = extract_text_with_pytesseract(PDF_PATH, dpi=150)
    total_raw_chars = sum(len(p.raw_text) for p in raw_pages)
    print(f"  -> OCR complete across {len(raw_pages)} pages ({total_raw_chars} raw characters extracted).")

    print("\n[STEP 2] Clean OCR Output & Filter Strictly to PDF Core Topics...")
    cleaned_pages, removed_lines = clean_and_filter_topics(raw_pages)
    total_clean_chars = sum(len(p.cleaned_text) for p in cleaned_pages)
    topics_found = sorted({p.topic for p in cleaned_pages})
    print(f"  -> Removed {removed_lines} noise/off-topic lines.")
    print(f"  -> Cleaned text size: {total_clean_chars} chars | Topics retained ({len(topics_found)}):")
    for t in topics_found:
        print(f"     - {t}")

    print("\n[STEP 3] Semantic Chunking (SentenceTransformer cosine breakpoints)...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    chunks = semantic_chunk_pages(cleaned_pages, embed_model, percentile_threshold=25.0)
    avg_len = sum(len(c.text) for c in chunks) / max(1, len(chunks))
    print(f"  -> Created {len(chunks)} semantic chunks (avg length: {avg_len:.1f} chars).")
    print(f"  -> Sample Chunk [0]: ({chunks[0].chunk_id}, Page {chunks[0].page_num}, {chunks[0].topic})")
    print(f"     {chunks[0].text[:160]}...")

    print("\n[STEP 4] Generating SentenceTransformer Embeddings (all-MiniLM-L6-v2)...")
    print("[STEP 5] Storing Chunks & Embeddings in ChromaDB Vector Store...")
    collection, embeddings = build_chromadb_vector_store(chunks, embed_model, CHROMA_DIR)
    print(f"  -> Embedding shape: {embeddings.shape} (384-dim normalized vectors)")
    print(f"  -> ChromaDB PersistentClient collection '{collection.name}' count: {collection.count()}")

    print("\n[STEP 6] Hybrid Search Retrieval (ChromaDB Dense + BM25Okapi Sparse + RRF)...")
    print("[STEP 7] Grounded Answer Generation...")
    retriever = HybridRAGRetriever(chunks, collection, embed_model, rrf_k=60)
    demo_queries = [
        "How does PyTesseract extract text from image-based PDFs?",
        "Why does Semantic Chunking use cosine similarity breakpoints?",
        "How does Hybrid Search combine ChromaDB and BM25 using RRF?",
    ]
    for q in demo_queries:
        hits = retriever.retrieve_hybrid(q, top_k=3)
        ans = generate_grounded_answer(q, hits, embed_model)
        print(f"\nQuery: {q}")
        print(f"Top-3 Hybrid Chunks (STEP 6): {[(c.chunk_id, f'p.{c.page_num}', round(s, 4)) for c, s in hits]}")
        print(f"Answer (STEP 7): {ans}")

    print("\n[STEP 8] Evaluation Tables (Naive RAG vs Required Hybrid RAG - 5 Methods) & RUN...")
    eval_cases = [
        EvalCase("How does PyTesseract OCR decode text from rasterized PDF pages?", {1, 2}),
        EvalCase("How does topic-scoped cleaning remove off-topic noise and hyphens?", {2}),
        EvalCase("How does semantic chunking detect topic transitions with cosine similarity?", {3, 4}),
        EvalCase("Why are SentenceTransformer all-MiniLM-L6-v2 embeddings L2 normalized?", {5, 6}),
        EvalCase("Why do dense embeddings struggle with rare acronyms and BM25Okapi identifiers?", {7, 10}),
        EvalCase("How does ChromaDB PersistentClient index vectors with HNSW cosine space?", {8, 9}),
        EvalCase("How does Reciprocal Rank Fusion RRF k=60 combine dense and sparse retrieval?", {10, 11}),
        EvalCase("What are the five evaluation methods Precision@K Recall@K MRR NDCG@K Faithfulness?", {12}),
    ]
    eval_results = evaluate_five_methods(retriever, embed_model, eval_cases, k=3)

    metrics = list(next(iter(eval_results.values())).keys())
    header = f"{'Method':<18} | " + " | ".join(f"{m:<12}" for m in metrics)
    print("\n" + header)
    print("-" * len(header))
    for method_name, scores in eval_results.items():
        row = f"{method_name:<18} | " + " | ".join(f"{scores[m]:<12.4f}" for m in metrics)
        print(row)

    print("\n" + "=" * 84)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 84)

    summary_stats: dict[str, str | int] = {
        "Source PDF": f"{PDF_PATH.name} ({num_pages} pages, {embedded_chars} embedded text chars)",
        "OCR Engine": "PyTesseract + Poppler (150 DPI)",
        "Noise/Off-Topic Lines Removed": removed_lines,
        "Semantic Chunks Created": len(chunks),
        "Embedding Model": "sentence-transformers/all-MiniLM-L6-v2 (384-dim)",
        "Vector Database": f"ChromaDB PersistentClient ({collection.count()} vectors, HNSW cosine)",
        "Hybrid Retrieval": "ChromaDB Dense + BM25Okapi Sparse + Reciprocal Rank Fusion (k=60)",
        "Evaluation Methods (5)": ", ".join(metrics),
    }
    return eval_results, summary_stats


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eval_results, summary_stats = run_pipeline()

    terminal_text = buf.getvalue()
    print(terminal_text, end="")
    TERMINAL_LOG_PATH.write_text(terminal_text, encoding="utf-8")

    screenshots = render_terminal_screenshots(terminal_text, SCREENSHOTS_DIR)
    build_output_document(
        docx_path=DOCX_REPORT_PATH,
        pdf_report_path=PDF_REPORT_PATH,
        screenshot_paths=screenshots,
        eval_results=eval_results,
        summary_stats=summary_stats,
    )
    print(f"\nSaved terminal screenshots ({len(screenshots)} images) to: {SCREENSHOTS_DIR}")
    print(f"Saved Word report to: {DOCX_REPORT_PATH}")
    print(f"Saved PDF report to: {PDF_REPORT_PATH}")


if __name__ == "__main__":
    main()
