# Retrieval Experiments

## Baseline configuration

- Repository: pallets/flask
- Chunking strategy: Recursive
- Chunk size: 512 tokens
- Overlap: 100 tokens
- Embedding input mode: metadata
- Embedding model: Alibaba-NLP/gte-modernbert-base
- Model revision: e7f32e3c00f91d699e8c43b53106206bcc72bb22
- Vectors: 751
- Dimensions: 768
- Search algorithm: Exact cosine similarity
- Top-K: 5
- Device: CPU

## Manual retrieval evaluation

| Question | Top-1 file | Top-1 score | Relevant results in Top-5 | Query embedding (ms) | Search (ms) |
|---|---|---:|---:|---:|---:|
| Request dispatch | | | | | |
| Signed session cookies | | | | | |
| Blueprint registration | | | | | |
| Exception handling | | | | | |
| Unrelated PyTorch question | | | | | |

## Observations

Record findings after running the experiments.

## Limitations

- No formal relevance dataset yet.
- No keyword retrieval.
- No reranking.
- No duplicate-context removal.
- No relevance threshold.
- No LLM answer generation.


## Persistent index management

- Storage format: Versioned index bundle
- Index ID generation: SHA-256 content address
- Schema version: 1
- Integrity verification: SHA-256 file checksums
- Duplicate registration: Idempotent
- Index ID:
- First registration time:
- Repeated registration time:
- Inspection time:
- Managed index search latency:
- Embeddings regenerated: 0