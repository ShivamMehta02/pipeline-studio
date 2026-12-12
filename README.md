# RAG Pipeline Studio

A working retrieval-augmented generation pipeline that runs entirely in the browser. No server, no API keys.

**Live:** https://shivammehta02.github.io/pipeline-studio/

Ask a question and watch it flow through each stage, then click any stage to inspect its output:

1. **Normalize**: tokenize, drop stopwords, light stemming
2. **BM25** keyword search (k1 1.5, b 0.75)
3. **Vector search**: 1,024-d hashed TF-IDF vectors (words + char trigrams), cosine similarity
4. **Reciprocal rank fusion**: score = Σ 1 / (k + rank)
5. **Re-rank**: IDF-weighted query coverage + phrase proximity
6. **Grounding guard**: refuses when evidence is below a threshold instead of guessing
7. **Answer**: extractive, with citations back to chunks

Tune chunk size, overlap, top-k, the RRF constant, context size and the guard threshold live, switch retrievers on and off, or paste your own documents.

The vector search and re-ranker are lightweight stand-ins for neural embeddings and a cross-encoder, so the whole thing stays a single static HTML file.

Built by [Shivam Mehta](https://github.com/ShivamMehta02).
