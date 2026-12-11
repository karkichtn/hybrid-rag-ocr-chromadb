# Hybrid RAG on Image-Based PDF (`hybrid-rag-ocr-chromadb`)

End-to-end Hybrid Retrieval-Augmented Generation (RAG) pipeline built on a 12-page image-based PDF (zero embedded text layer), evaluated across 5 standard RAG metrics.

## Pipeline Overview

- **STEP 0 (Run Info & PDF Check):** Verifies the 12-page image-based PDF (`data/enterprise_ai_rag_guide.pdf`) has 0 embedded text characters.
- **STEP 1 (Load & Extract - OCR):** Rasterizes PDF pages via Poppler (`pdf2image`) and extracts text using `pytesseract`.
- **STEP 2 (Clean & Topic Filter):** Repairs OCR line-wrap hyphenations, strips headers/footers/noise, and retains only content on the 5 core PDF topics.
- **STEP 3 (Semantic Chunking):** Splits cleaned text at consecutive `SentenceTransformer` cosine-similarity breakpoints (25th percentile).
- **STEP 4 (Embeddings):** Generates 384-dim normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- **STEP 5 (Vector Store):** Indexes chunks, embeddings, and metadata in a persistent `ChromaDB` collection (`hnsw:space=cosine`).
- **STEP 6 & 7 (Hybrid Retrieval & Grounded Answers):** Combines ChromaDB dense search + `BM25Okapi` sparse search via Reciprocal Rank Fusion (`RRF, k=60`) and synthesizes page-cited answers.
- **STEP 8 (5-Method Evaluation):** Compares **Naive RAG (Dense-only & BM25-only)** vs **Required Hybrid RAG (RRF)** across:
  1. `Precision@3`
  2. `Recall@3`
  3. `MRR` (Mean Reciprocal Rank)
  4. `NDCG@3` (Normalized Discounted Cumulative Gain)
  5. `Faithfulness` (Answer-to-Context cosine similarity)

## Setup & Run

```bash
# 1. System dependencies (macOS)
brew install tesseract poppler

# 2. Python environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Generate image-based PDF & run full pipeline + report
python run_all.py
```

Outputs (terminal log, terminal screenshots, `.docx` and `.pdf` reports) are saved to `outputs/`.

- **Google Drive Output Report:** https://docs.google.com/document/d/15xbjLTBESgUZMEh8C2H83Cg02gmf9e7z/edit?usp=drivesdk&ouid=108696656115091884958&rtpof=true&sd=true
