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

| Repository | Paths | Documents | Clone (s) | Discovery (s) | Extraction (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| pypa/sampleproject | 12 | 10 | 1.750 | 0.086 | 0.079 | 1.918 |
| pallets/flask (run 1) | 236 | 216 | 2.587 | 0.061 | 0.295 | 2.944 |
| pallets/flask (run 2) | 236 | 216 | 2.284 | 0.095 | 0.261 | 2.642 |
| pallets/flask (run 3) | 236 | 216 | 2.115 | 0.033 | 0.121 | 2.273 |
| expressjs/express | 216 | 177 | 1.899 | 0.036 | 0.090 | 2.026 |

## Repository Snapshots

- sampleproject: 621e4974ca25ce531773def586ba3ed8e736b3fc
- Flask: 49943b5a94413a530761350f04e896f76e8d620e
- Express: 43fca52d28a422c8be48fd489cbd4f2d6152bab6

## Findings

- Cloning dominates ingestion latency.
- All selected candidates were successfully extracted.
- Flask ingestion results were consistent across repeated runs.
- Repository caching is a potential future optimization.

## Verification

59 automated tests passed.

## Limitations

- Default branch only
- Public repositories only
- UTF-8 content support
- No repository caching
- No comprehensive secret detection
- No hard download or filesystem resource isolation