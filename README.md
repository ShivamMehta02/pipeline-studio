# RAG Pipeline Studio

A working retrieval-augmented generation pipeline that runs entirely in the browser. No server, no API keys.

**Live:** https://shivammehta02.github.io/pipeline-studio/

Ask a question and watch it flow through each stage, then click any stage to inspect its output:

1. **Normalize**: tokenize, drop stopwords, light stemming
2. **Sparse retrieval: BM25** (k1 1.5, b 0.75)
3. **Dense retrieval: all-MiniLM-L6-v2** (384-d sentence embeddings, run in the browser with transformers.js / ONNX), cosine similarity
4. **Hybrid fusion: reciprocal rank fusion**, score = Σ 1 / (k + rank)
5. **Re-rank: cross-encoder**, ms-marco-MiniLM-L-6-v2 in the browser (free), or **Cohere rerank-v3.5** with your own API key (kept in session storage, sent only to api.cohere.com)
6. **Grounding guard**: refuses when evidence (max of re-ranker relevance and IDF-weighted keyword coverage) is below a threshold
7. **Answer**: extractive, with citations back to chunks

Tune chunk size, overlap, top-k, the RRF constant, context size and the guard threshold live, switch retrievers on and off, or paste your own documents.

Models (~45 MB) download from the Hugging Face CDN on first visit and are cached by the browser. No backend, no stored keys.

Built by [Shivam Mehta](https://github.com/ShivamMehta02).
