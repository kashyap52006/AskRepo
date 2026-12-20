# Embedding Experiments

## Baseline configuration

- Model: Alibaba-NLP/gte-modernbert-base
- Device: CPU
- RAM: 15.68 GB
- Dimensions: 768
- Maximum input tokens: 8192
- Data type: float32
- Normalized embeddings: Yes
- Batch size: 8

## Environment

- Python: 3.13.5
- PyTorch: 2.16.0+cpu
- NumPy: 2.5.5
- Sentence Transformers: 5.7.0
- Transformers: 4.57.6

## Flask benchmark

Commit: 49943b5a94413a530761350f04e896f76e8d620e

| Metric | Recursive | AST |
|---|---:|---:|
| Chunks | 751 | 1278 |
| Average model tokens | 492.46 | 273.08 |
| Maximum model tokens | 733 | 692 |
| Oversized inputs | 0 | 0 |
| Sample size | 24 | 24 |
| Embedding time (s) | 23.008 | 17.426 |
| Throughput (chunks/s) | 1.04 | 1.38 |
| Estimated full time (s) | 719.97 | 927.95 |

## Embedding input strategies

- Raw: original source content.
- Path: file path and source content.
- Metadata: path, language, symbol name, symbol kind
  and source content.

## Findings

- Chunking and embedding tokenizers produce
  different token counts.
- AST chunks are faster to embed individually.
- AST produces more vectors overall.
- Retrieval quality has not yet been evaluated.