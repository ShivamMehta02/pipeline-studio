# RAG Pipeline Studio

A working retrieval-augmented generation pipeline that runs entirely in the browser. No server, no API keys.

**Live:** https://shivammehta02.github.io/pipeline-studio/

Ask a question and watch it flow through each stage, then click any stage to inspect its output:

1. **Normalize**: tokenize, drop stopwords, light stemming
2. **Sparse retrieval: BM25** (k1 1.5, b 0.75)
3. **Dense retrieval: all-MiniLM-L6-v2** (384-d sentence embeddings via transformers.js / ONNX, in a Web Worker), indexed in an **HNSW graph** (the ANN index Qdrant uses) with tunable `m`, `ef_construct` and `ef`; the inspector shows layers, distance checks and recall vs exact search
4. **Hybrid fusion: reciprocal rank fusion**, score = Σ 1 / (k + rank)
5. **Re-rank: cross-encoder**, ms-marco-MiniLM-L-6-v2 in the browser (free), or **Cohere rerank-v3.5** with your own API key (kept in session storage, sent only to api.cohere.com)
6. **Grounding guard**: refuses when evidence (max of re-ranker relevance and IDF-weighted keyword coverage) is below a threshold
7. **Answer**: extractive, with citations back to chunks

## Evaluation

- **Golden set**: 18 hand-written questions with expected source documents and answer keywords, including 4 out-of-scope questions that must be refused
- **Synthetic set**: questions generated from the corpus, then merged only after checks: too short, ambiguous label (keyword in several docs), label not grounded in its doc, lexical duplicates (Jaccard ≥ 0.6), semantic duplicates (embedding cosine ≥ 0.90), per-document cap
- **Metrics**: Hit@1, Recall@3, MRR and nDCG@5 for BM25, dense HNSW, hybrid RRF and hybrid + rerank; plus context recall, answer rate and correct-refusal rate

Tune chunk size, overlap, top-k, the RRF constant, context size and the guard threshold live, switch retrievers on and off, or paste your own documents.

Models (~45 MB) download from the Hugging Face CDN on first visit and are cached by the browser. No backend, no stored keys.

Built by [Shivam Mehta](https://github.com/ShivamMehta02).
