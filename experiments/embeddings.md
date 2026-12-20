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
- Revision: e7f32e3c00f91d699e8c43b53106206bcc72bb22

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


## Batch size optimization

Input mode: metadata
Dataset: Flask recursive
Sample size: 24

| Batch size | Time (s) | Chunks/s | Minimum cosine |
|---|---:|---:|---:|
| 2 | 18.006 | 1.33 | 1.000000 |
| 4 | 22.107 | 1.09 | 1.000000 |
| 8 | 29.392 | 0.82 | 1.000000 |
| 16 | 35.044 | 0.68 | 1.000000 |

Selected batch size: 2

Reason: Batch size 2 achieved the highest throughput (1.33 chunks/s on the 4-size sweep, and 1.48 chunks/s across 2 repeats) and fastest completion time while maintaining perfect embedding consistency (1.000000 minimum cosine). Larger batch sizes degraded CPU performance due to sequence padding overhead and compute saturation.

## Complete collection

- Chunk count: 751
- Vector dimensions: 768
- Data type: float32
- Model revision: e7f32e3c00f91d699e8c43b53106206bcc72bb22
- Embedding time: 1127.223s
- Throughput: 0.67 chunks/s
- Artifact size: 2.569 MiB
