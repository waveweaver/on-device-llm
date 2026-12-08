# Attribution

Nothing below is redistributed in this repository: the models, the evaluation text and the
llama.cpp binaries are downloaded separately (see the README, "Reproduce"). Only the measured
results are committed.

## Model

| Model | Source | Revision | License |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct, GGUF files `qwen2.5-0.5b-instruct-{fp16,q8_0,q4_k_m,q2_k}.gguf`, by the Qwen team (Alibaba Cloud) | [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | commit `9217f5db79a29953eb74d5343926648285ec7e67`; the SHA-256 of every file used is in `reports/results/run_metadata.json` and matches the files at that commit | Apache-2.0 |

The 14 own quantizations (`own-*.gguf`) are derived from the fp16 file above with
`llama-quantize` and are covered by the same Apache-2.0 license. They are not published here.

## Data

| Dataset | Source | Revision | License |
|---|---|---|---|
| WikiText-2 (raw, v1), by S. Merity, C. Xiong, J. Bradbury, R. Socher, "Pointer Sentinel Mixture Models", 2016. The *test* split is used for perplexity and KL divergence, the *train* split for the importance matrix | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), files `wikitext-2-raw-v1/{test,train}-00000-of-00001.parquet` | commit `b08601e04326c79dfdd32d625aee71d232d685c3` (SHA-256 test `5f1bea06...`, train `e83889ba...`, matching the files used) | CC BY-SA 3.0 (text from Wikipedia) |

## Tools

| Tool | Version | License | Used for |
|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors | prebuilt release `b12909` (Windows, CPU, x64), commit `04586184c` | MIT | `llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-bench` and `llama-server` (the app-latency measurements). The release bundles the LLVM OpenMP runtime (`libomp.dll`, Apache-2.0 with LLVM exception) |

No mobile app or other inference framework is used; "what an app sees" is measured through
`llama-server`'s HTTP API.

## Python libraries

Used as installed dependencies (minimum versions in `pyproject.toml`); none is vendored. The
versions below are the ones installed in the environment this repository was tested in.

| Library | Version | License |
|---|---|---|
| pandas | 2.3.3 | BSD-3-Clause |
| pyarrow (reads the WikiText-2 parquet files) | 26.0.1 | Apache-2.0 |
| Matplotlib | 3.11.2 | Matplotlib license (PSF-based) |
| psutil (peak memory of `llama-server`) | 7.2.2 | BSD-3-Clause |
| Requests (`llama-server` HTTP client) | 2.34.2 | Apache-2.0 |
| pytest (tests only) | 9.2.0 | MIT |
| Ruff (lint only) | 0.17.6 | MIT |
