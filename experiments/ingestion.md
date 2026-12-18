# Repository Ingestion Experiments

## Architecture

- Public GitHub repositories
- Shallow cloning with depth 1
- Commit-specific file discovery using git ls-tree
- Combined allowlist and exclusion policy
- Batch blob extraction using git cat-file
- Strict UTF-8 decoding
- Commit-specific document metadata

## Resource Configuration

- Maximum file size: 256 KiB
- Maximum selected files: 5000
- Maximum selected bytes: 32 MiB
- Clone timeout: 120 seconds

## Flask Baseline

Commit: 49943b5a94413a530761350f04e896f76e8d620e

- Tracked paths: 236
- Selected candidates: 216
- Extracted documents: 216
- Total lines: 34548
- Total bytes: 1156234
- Content extraction time: 0.117 seconds

## File Size Experiment

| Limit (KiB) | Accepted | Selected Bytes |
|---|---:|---:|
| 32 | 211 | 884215 |
| 64 | 214 | 1014786 |
| 128 | 216 | 1156234 |
| 256 | 216 | 1156234 |
| 512 | 216 | 1156234 |

## Cross-Repository Benchmark

| Repository | Commit SHA | Documents | Total Time |
|---|---|---:|---:|
| pypa/sampleproject | 621e4974ca25ce531773def586ba3ed8e736b3fc | 10 | 1.918s |
| pallets/flask | 49943b5a94413a530761350f04e896f76e8d620e | 216 | 2.642s |
| expressjs/express |43fca52d28a422c8be48fd489cbd4f2d6152bab6 | 177 | 2.026s |

## Limitations

- Default branch only
- Public repositories only
- UTF-8 content support
- No repository caching
- No comprehensive secret detection
- No hard download or filesystem resource isolation