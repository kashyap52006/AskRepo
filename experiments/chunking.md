## Summary of Chunking Strategies

Flask snapshot:
49943b5a94413a530761350f04e896f76e8d620e

Configuration: 512 tokens, up to 100 overlapping tokens.

| Strategy | Chunks | Tokens | Symbol Preservation |
|---|---:|---:|---:|
| Token | 747 | 320296 | 87.61% |
| Recursive | 751 | 304790 | 90.34% |
| AST | 1307 | 287675 | 100.00% |

## Engineering Decision

- Recursive chunking is the provisional default.
- Fixed-token chunking is the experimental control.
- AST chunking is retained as a code-aware alternative.
- Whitespace-only chunks are removed before embedding.
- No final strategy is selected until retrieval evaluation.

## Limitations

- AST parsing currently supports Python.
- The tokenizer is provisionally cl100k_base.
- Symbol preservation is not a retrieval-quality metric.
- Exports do not yet include a separate configuration manifest.