"""Generate a 12-page image-based PDF with embedded text inside page images.

Every page is rendered as a high-resolution PNG image using Pillow and then
assembled into a PDF with zero selectable text layer, requiring OCR (PyTesseract)
to extract the text.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PDF = OUTPUT_DIR / "enterprise_ai_rag_guide.pdf"

# A4 at ~150 DPI for crisp OCR and fast processing
PAGE_W, PAGE_H = 1240, 1754

PAGES: list[dict] = [
    {
        "page_num": 1,
        "topic": "OCR and Document Ingestion",
        "title": "1. Optical Character Recognition (OCR) in Enterprise RAG",
        "paragraphs": [
            "Modern enterprise knowledge bases frequently store critical information inside scanned contracts, invoices, technical manuals, and image-based PDF documents. Unlike native digital PDFs that embed selectable Unicode character streams, image-based PDFs store each page solely as a rasterized bitmap image.",
            "Optical Character Recognition (OCR) bridges this gap by converting pixel-level glyph patterns into machine-readable text. PyTesseract, a Python wrapper around Google's Tesseract OCR engine, uses LSTM-based sequence recognition to decode text lines from high-resolution page images.",
            "Before running OCR, PDF pages must be rasterized at an appropriate resolution—typically 150 to 300 DPI—using tools such as Poppler (pdftoppm via pdf2image). Higher DPI improves character boundary detection for small fonts, subscripts, and dense technical tables.",
        ],
        "bullets": [
            "Rasterize image-only PDFs to RGB or grayscale PNGs at >= 150 DPI.",
            "Apply Tesseract Page Segmentation Modes (PSM) suited to multi-block layouts.",
            "Preserve page numbers as metadata for downstream citation and auditing.",
        ],
        "noise": "[Unrelated Sidebar: Office cafeteria serves pasta on Fridays at 1:00 PM.]",
    },
    {
        "page_num": 2,
        "topic": "OCR and Document Ingestion",
        "title": "1.2 Handling OCR Artifacts and Topic-Scoped Cleaning",
        "paragraphs": [
            "Raw OCR output inevitably contains structural noise: running headers, page footers, stray punctuation, broken line-end hyphenations, and irrelevant boilerplate such as watermarks or unrelated sidebars. Feeding uncleaned OCR text directly into a vector index degrades retrieval precision.",
            "A disciplined text-cleaning pipeline normalizes Unicode characters, rejoins hyphenated words split across line breaks, collapses redundant whitespace, and strips recurring header or footer patterns.",
            "Equally important is topic-scoped filtering. When a document contains off-topic blocks—such as advertisements, administrative notices, or unrelated memos—topic filtering ensures that only sentences aligned with the target technical domain enter the RAG corpus.",
        ],
        "bullets": [
            "Normalize whitespace and repair hyphenated line wraps.",
            "Remove boilerplate headers, page numbers, and non-content symbols.",
            "Filter out off-topic sentences so only core domain topics remain.",
        ],
        "noise": "[Advertisement: Upgrade your desk chair with 20% off at OfficeMart.]",
    },
    {
        "page_num": 3,
        "topic": "Semantic Chunking",
        "title": "2. Semantic Chunking vs. Fixed-Size Splitting",
        "paragraphs": [
            "Traditional document chunking splits text every N characters or tokens with a fixed overlap. While simple, fixed-size splitting frequently severs complete thoughts mid-sentence or merges two unrelated topics into a single vector, diluting semantic focus.",
            "Semantic chunking overcomes this limitation by grouping sentences according to meaning rather than arbitrary character counts. Each sentence is first embedded into a dense vector space using a sentence embedding model.",
            "By measuring the cosine similarity between consecutive sentences—or sliding windows of adjacent sentences—the algorithm detects natural topic transitions. Whenever similarity drops sharply below a chosen percentile threshold, a new chunk boundary is created.",
        ],
        "bullets": [
            "Sentence segmentation preserves grammatical completeness.",
            "Consecutive cosine similarity identifies semantic shift points.",
            "Breakpoint thresholds (e.g., 25th percentile) adapt to document density.",
        ],
        "noise": "[Notice: Building fire drill scheduled for next Tuesday morning.]",
    },
    {
        "page_num": 4,
        "topic": "Semantic Chunking",
        "title": "2.2 Designing Production Semantic Chunkers",
        "paragraphs": [
            "In production RAG pipelines, pure similarity-based splitting is paired with minimum and maximum chunk length guards. Very short fragments lack sufficient context for generation, whereas overly long chunks exceed embedding model token limits.",
            "A practical semantic chunker merges tiny adjacent segments until a minimum character or sentence count is reached, and splits oversized segments at the lowest internal similarity point if they exceed the maximum token budget.",
            "Each resulting semantic chunk retains rich metadata, including its source page number, detected topic label, and sequential chunk index. This metadata enables filtered retrieval and transparent source attribution.",
        ],
        "bullets": [
            "Enforce min_chunk_chars (e.g., 150) and max_chunk_chars (e.g., 900).",
            "Attach page_num, topic, and chunk_id metadata to every chunk.",
            "Semantic chunks yield higher Recall@K and cleaner LLM context windows.",
        ],
        "noise": "[Weather Update: Sunny skies expected throughout the weekend.]",
    },
    {
        "page_num": 5,
        "topic": "Sentence Transformer Embeddings",
        "title": "3. Dense Embeddings with Sentence Transformers",
        "paragraphs": [
            "Sentence Transformers (SBERT) adapt pretrained transformer encoders using Siamese and triplet network architectures to produce semantically meaningful fixed-dimensional sentence and paragraph embeddings.",
            "Unlike standard BERT token pooling, which requires expensive cross-encoder pair comparisons, Sentence Transformers map each text passage independently into a 384-dimensional or 768-dimensional vector space where cosine similarity directly reflects semantic relatedness.",
            "Models such as all-MiniLM-L6-v2 offer an exceptional balance between inference speed and retrieval accuracy, enabling fast local CPU or GPU indexing of thousands of semantic chunks.",
        ],
        "bullets": [
            "all-MiniLM-L6-v2 outputs 384-dimensional L2-normalized embeddings.",
            "Bi-encoder architecture supports precomputing document vectors offline.",
            "Cosine similarity between query and chunk vectors powers dense search.",
        ],
        "noise": "[Cafeteria Special: Fresh mango smoothies available until 4 PM.]",
    },
    {
        "page_num": 6,
        "topic": "Sentence Transformer Embeddings",
        "title": "3.2 Embedding Normalization and Query Encoding",
        "paragraphs": [
            "When storing embeddings in a vector database, L2 normalization ensures that every vector lies on the unit hypersphere. Under unit normalization, inner product and cosine similarity become mathematically identical, accelerating similarity search.",
            "At query time, the exact same Sentence Transformer model must encode the user's natural language question into the shared embedding space. Any mismatch between indexing and query encoders invalidates distance comparisons.",
            "Asymmetric retrieval tasks—where short queries match longer explanatory passages—benefit from models trained on MS MARCO and Natural Questions datasets, which align question phrasing with declarative answer passages.",
        ],
        "bullets": [
            "Always use identical model weights for indexing and querying.",
            "Normalize embeddings (normalize_embeddings=True) for fast cosine scoring.",
            "Batch encoding improves throughput during corpus ingestion.",
        ],
        "noise": "[Parking Alert: Level B2 will be closed for repainting on Sunday.]",
    },
    {
        "page_num": 7,
        "topic": "Sentence Transformer Embeddings",
        "title": "3.3 Limitations of Pure Dense Retrieval",
        "paragraphs": [
            "Despite strong paraphrasing and conceptual matching capabilities, dense bi-encoder embeddings can struggle with exact lexical matches. Rare acronyms, error codes, product SKUs, and specific function names may be compressed away in a fixed-size vector.",
            "For example, a query asking specifically for 'Reciprocal Rank Fusion RRF k=60' or 'BM25Okapi' might retrieve conceptually similar ranking paragraphs while missing the exact passage containing the literal identifier.",
            "Recognizing this limitation motivates combining dense semantic embeddings with sparse lexical retrieval in a hybrid search architecture.",
        ],
        "bullets": [
            "Dense vectors excel at synonyms and conceptual similarity.",
            "Dense vectors can underperform on rare keywords and exact identifiers.",
            "Combining dense and sparse signals resolves both failure modes.",
        ],
        "noise": "[HR Reminder: Submit annual leave requests before month-end.]",
    },
    {
        "page_num": 8,
        "topic": "Vector Databases and ChromaDB",
        "title": "4. Vector Databases and ChromaDB Architecture",
        "paragraphs": [
            "A vector database indexes high-dimensional embeddings alongside raw documents and structured metadata, enabling sub-linear Approximate Nearest Neighbor (ANN) search at scale.",
            "ChromaDB is an open-source, developer-friendly vector database built for AI applications. It supports both in-memory ephemeral clients for rapid prototyping and PersistentClient storage backed by SQLite and HNSW (Hierarchical Navigable Small World) graph indexes.",
            "In ChromaDB, documents are organized into collections. Each record stores a unique string ID, the document text, a precomputed or auto-computed embedding vector, and a JSON-serializable metadata dictionary.",
        ],
        "bullets": [
            "PersistentClient writes collections to disk for repeatable querying.",
            "HNSW index enables fast cosine, L2, or inner-product similarity search.",
            "Metadata filters (where={'topic': ...}) narrow search scope cleanly.",
        ],
        "noise": "[Sports Club: Table tennis tournament starts this Thursday.]",
    },
    {
        "page_num": 9,
        "topic": "Vector Databases and ChromaDB",
        "title": "4.2 Indexing Best Practices in ChromaDB",
        "paragraphs": [
            "When configuring a ChromaDB collection for Sentence Transformer embeddings, setting the collection distance metric to cosine (hnsw:space='cosine') aligns the HNSW graph directly with semantic similarity.",
            "Idempotent ingestion pipelines should either upsert records with deterministic chunk IDs or reset the collection during full re-indexing to avoid duplicate chunks skewing top-k results.",
            "Storing both the cleaned text and structured metadata (source file, page number, topic) inside ChromaDB allows downstream RAG components to construct grounded citations without extra database lookups.",
        ],
        "bullets": [
            "Configure collection metadata={'hnsw:space': 'cosine'}.",
            "Use deterministic IDs or upsert() to prevent duplicate chunks.",
            "Retrieve documents, metadatas, and distances in a single query call.",
        ],
        "noise": "[Lost and Found: A blue umbrella was left near Reception.]",
    },
    {
        "page_num": 10,
        "topic": "Hybrid RAG and Evaluation",
        "title": "5. Hybrid Search RAG: Dense + Sparse BM25",
        "paragraphs": [
            "Hybrid Search RAG unifies two complementary retrieval paradigms: dense vector search (via ChromaDB and Sentence Transformers) and sparse lexical search (via BM25Okapi). Dense search captures semantic intent, while BM25 rewards exact keyword overlap and inverse document frequency.",
            "To combine ranked lists from heterogeneous scoring scales, Reciprocal Rank Fusion (RRF) assigns each document a fused score: RRF(d) = sum over retrievers of 1 / (k + rank_r(d)), where k is typically 60.",
            "RRF requires no brittle score normalization between cosine similarity and unbounded BM25 scores, consistently outperforming either individual retriever across diverse enterprise queries.",
        ],
        "bullets": [
            "Dense retriever: ChromaDB cosine similarity over SentenceTransformer vectors.",
            "Sparse retriever: BM25Okapi over tokenized semantic chunks.",
            "Fusion: Reciprocal Rank Fusion (RRF, k=60) merges both rankings.",
        ],
        "noise": "[Travel Desk: Book domestic flights at least 7 days in advance.]",
    },
    {
        "page_num": 11,
        "topic": "Hybrid RAG and Evaluation",
        "title": "5.2 Grounded Answer Generation in Hybrid RAG",
        "paragraphs": [
            "Once Hybrid Search retrieves the top-k most relevant semantic chunks, the RAG generator synthesizes a concise, factual answer strictly grounded in the retrieved context.",
            "Grounding the response in retrieved passages with explicit page and topic citations minimizes hallucination and makes every claim auditable by end users.",
            "Even without an external commercial LLM API, extractive-synthesized generation can select and compose the highest-scoring sentences from the fused top-k chunks, ensuring deterministic, verifiable outputs.",
        ],
        "bullets": [
            "Pass top-k RRF-ranked chunks as the grounded context window.",
            "Cite source page numbers and topics alongside generated answers.",
            "Avoid unsupported claims outside the retrieved evidence.",
        ],
        "noise": "[IT Helpdesk: Restart your VPN client if Wi-Fi drops.]",
    },
    {
        "page_num": 12,
        "topic": "Hybrid RAG and Evaluation",
        "title": "5.3 Five Core RAG Evaluation Methods",
        "paragraphs": [
            "Evaluating a Hybrid RAG system rigorously requires measuring both retrieval quality and answer grounding. Five standard evaluation methods provide a complete diagnostic picture: Precision@K, Recall@K, Mean Reciprocal Rank (MRR), NDCG@K, and Context Faithfulness.",
            "Precision@K measures the fraction of top-K retrieved chunks that are truly relevant, whereas Recall@K measures how many of all relevant chunks in the corpus were successfully retrieved. MRR evaluates how early the first relevant chunk appears in the ranking.",
            "NDCG@K (Normalized Discounted Cumulative Gain) accounts for graded relevance and position discounting, while Faithfulness (Context-Answer Semantic Similarity) verifies that the generated answer remains semantically faithful to the retrieved evidence.",
        ],
        "bullets": [
            "1. Precision@K: Fraction of top-K results that are relevant.",
            "2. Recall@K: Coverage of relevant chunks within top-K results.",
            "3. MRR: Average reciprocal rank of the first relevant result.",
            "4. NDCG@K: Position-discounted ranking quality metric.",
            "5. Faithfulness: Cosine similarity between answer and retrieved context.",
        ],
        "noise": "[Event: Annual photography contest submissions close Friday.]",
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_page_image(page: dict) -> Image.Image:
    img = Image.new("RGB", (PAGE_W, PAGE_H), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_header = _load_font(20, bold=True)
    font_title = _load_font(34, bold=True)
    font_body = _load_font(24, bold=False)
    font_bullet = _load_font(23, bold=False)
    font_noise = _load_font(18, bold=False)

    # Top banner
    draw.rectangle([(60, 50), (PAGE_W - 60, 105)], fill=(235, 242, 252), outline=(180, 200, 230), width=2)
    draw.text((80, 66), f"ENTERPRISE AI & HYBRID RAG GUIDE  |  Topic: {page['topic']}", fill=(30, 64, 130), font=font_header)

    y = 145
    # Title
    for line in textwrap.wrap(page["title"], width=52):
        draw.text((70, y), line, fill=(15, 23, 42), font=font_title)
        y += 46

    draw.line([(70, y + 10), (PAGE_W - 70, y + 10)], fill=(203, 213, 225), width=2)
    y += 40

    # Paragraphs
    for para in page["paragraphs"]:
        for line in textwrap.wrap(para, width=78):
            draw.text((70, y), line, fill=(30, 41, 59), font=font_body)
            y += 36
        y += 22

    # Key takeaways box
    box_top = y + 10
    bullet_lines = []
    for b in page["bullets"]:
        wrapped = textwrap.wrap(f"- {b}", width=72)
        bullet_lines.extend(wrapped)
    box_height = 60 + len(bullet_lines) * 34 + 20
    draw.rectangle([(70, box_top), (PAGE_W - 70, box_top + box_height)], fill=(248, 250, 252), outline=(148, 163, 184), width=2)
    draw.text((90, box_top + 18), "Key Technical Takeaways:", fill=(15, 23, 42), font=font_header)
    by = box_top + 56
    for bl in bullet_lines:
        draw.text((95, by), bl, fill=(51, 65, 85), font=font_bullet)
        by += 34

    # Off-topic noise block near bottom (to test topic-scoped cleaning)
    noise_y = PAGE_H - 165
    draw.rectangle([(70, noise_y), (PAGE_W - 70, noise_y + 48)], fill=(254, 249, 235), outline=(234, 179, 8), width=1)
    draw.text((85, noise_y + 12), page["noise"], fill=(120, 80, 10), font=font_noise)

    # Footer
    draw.line([(70, PAGE_H - 95), (PAGE_W - 70, PAGE_H - 95)], fill=(226, 232, 240), width=1)
    draw.text((70, PAGE_H - 75), f"Page {page['page_num']} of {len(PAGES)}", fill=(100, 116, 139), font=font_noise)

    return img


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = [render_page_image(p) for p in PAGES]
    images[0].save(
        OUTPUT_PDF,
        save_all=True,
        append_images=images[1:],
        resolution=150.0,
    )
    print(f"Generated image-based PDF: {OUTPUT_PDF} ({len(images)} pages)")


if __name__ == "__main__":
    main()
