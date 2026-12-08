# on-device-llm

How much quality, speed and memory a small language model trades when it is quantized to run
on a laptop CPU with llama.cpp. The model is Qwen2.5-0.5B-Instruct. The study compares the
GGUF files the Qwen team publishes with 14 quantizations made here from the fp16 model, with
and without an importance matrix. It measures:

* how far each model's next-token distribution moves from fp16 (KL divergence);
* perplexity;
* throughput at 1, 4 and 8 threads;
* what an app would see: load time, time to first token, decode speed and peak memory.

All numbers are measured on one laptop CPU (AMD Ryzen 7 5800H, as recorded by `llama-bench` in
`speed.csv`) under Windows 11. llama.cpp is the prebuilt release `b12909` (CPU, x64), which is
commit `04586184c`: the release tag is in `run_metadata.json`, the commit in `speed.csv` and
`quantize_summary.json`.

## Method

| | |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (Apache-2.0): the official fp16, q8_0, q4_k_m and q2_k files |
| Own quantizations | `llama-quantize` from the fp16 file: Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_0, Q3_K_M, Q2_K, each plain and with an importance matrix |
| Importance matrix | `llama-imatrix` on the first 100 × 512 tokens of WikiText-2 **train** |
| Quality | `llama-perplexity` on 40 × 512 = 20,480 tokens of WikiText-2 **test**: perplexity, and the KL divergence of every token's predicted distribution from the fp16 model's (mean, 99th percentile, same top token %) |
| Throughput | `llama-bench`: prompt processing (512 tokens) and generation (128 tokens), 5 repetitions, 1 / 4 / 8 threads |
| App latency | `llama-server`, 4 threads, greedy decoding of 128 tokens, 5 prompts × 3 repetitions: load time until `/health` is OK, time to first streamed token, decode rate, peak working set of the process |

KL divergence from fp16 is the main quality measure. It compares every token's predicted
distribution with the fp16 model's, so it detects degradation that perplexity can miss.

## Results

### Quality vs size

| File | Size (MiB) | Bits / weight | Perplexity | Mean KLD | 99th pct KLD | Same top token |
|---|---:|---:|---:|---:|---:|---:|
| fp16 (official) | 1,208 | 16 | 14.13 | 0 | 0 | 100% |
| q8_0 (official = own) | 644 | 8.5 | 14.21 | 0.0022 | 0.013 | 97.4% |
| Q6_K (own) | 620 | 8.2 | 14.22 | 0.0036 | 0.023 | 96.5% |
| **Q5_K_M + imatrix** | 498 | 6.6 | **14.26** | **0.0134** | 0.094 | 93.7% |
| Q5_K_M | 498 | 6.6 | 14.44 | 0.0191 | 0.133 | 92.7% |
| **Q4_K_M + imatrix** | 469 | 6.2 | **14.58** | **0.0274** | 0.193 | 91.3% |
| q4_k_m (official) | 469 | 6.2 | 14.64 | 0.0328 | 0.253 | 90.7% |
| Q4_K_M | 469 | 6.2 | 14.80 | 0.0320 | 0.228 | 90.4% |
| Q3_K_M + imatrix | 412 | 5.4 | 15.23 | 0.0724 | 0.495 | 85.5% |
| Q4_0 + imatrix | 410 | 5.4 | 15.93 | 0.1044 | 0.716 | 83.4% |
| Q2_K + imatrix | 396 | 5.2 | 15.95 | 0.1247 | 0.966 | 81.6% |
| q2_k (official) | 396 | 5.2 | 16.11 | 0.1308 | 1.046 | 81.5% |

(All 18 files, including the remaining plain variants: [reports/summary.md](reports/summary.md).
Bits / weight is what `llama-quantize` reports for the own files; the official q8_0, q4_k_m and
q2_k files have exactly the same byte size as the own plain files of the same type
(`run_metadata.json`) and are given the same value. fp16 is 16 bits by definition.)

![Size vs KL divergence](reports/figures/size_vs_kld.png)

**For this model, the type names do not match the actual bit widths.** llama.cpp's k-quants
need rows that are a multiple of 256 values, and Qwen2.5-0.5B's hidden size is 896. So for
145 tensors `llama-quantize` falls back to a larger legacy type: q4_0/q5_0 for Q2_K, q5_0/q8_0
for Q4_K_M, q8_0 for Q6_K (`reports/results/bits_per_weight.csv` and
`reports/results/fallback_types.csv`). The "Q2_K" file really stores 5.2 bits per weight, and
"Q4_K_M" 6.2. Q2_K, Q3_K_M and Q4_0 end up within about 4% of each other in size. The
151,936-token embedding table and the output matrix (the same 896 × 151,936 shape, stored
separately in this GGUF) are 22% of the weights each, 43% together
(`reports/results/quantize_summary.json`), and even Q2_K keeps them at q4_0 and q8_0.
Together these are why the smallest file is still a third of fp16.

Findings:

* **The importance matrix is worth using.** It cuts mean KL divergence by 30% at Q5_K_M, 14%
  at Q4_K_M and Q3_K_M, 13% at Q4_0 and Q2_K, and makes no difference at 8 and 6 bits. It costs
  one calibration pass over 51k tokens of text. **Caveat: these gains are in-domain.** The
  importance matrix is computed on WikiText-2 *train*, and KL divergence is measured on
  WikiText-2 *test*: different tokens, but the same domain (Wikipedia articles). The gain on
  other text, such as instructions or chat, has not been measured and may be smaller.
* **The best small file is Q4_K_M with an importance matrix.** At 39% of the fp16 size it
  keeps the same top token 91% of the time, and its perplexity is 3% above fp16. It is
  slightly better than the official q4_k_m file, which has the same size and was made without
  this calibration text.
* **Below about 6 bits per weight, quality drops quickly.** Mean KLD is 2.6× higher at
  Q3_K_M (5.4 bits) than at Q4_K_M. At the same 5.4 bits, Q3_K_M beats Q4_0.

### Throughput (tokens/s, llama-bench)

| File | Prompt, 1 thread | Prompt, 8 threads | Generate, 1 thread | Generate, 4 threads | Generate, 8 threads |
|---|---:|---:|---:|---:|---:|
| fp16 | 36 | 259 | 14.8 | 19.2 | 17.0 |
| q8_0 (official) | 50 | 223 | 21.3 | 36.6 | 31.5 |
| Q4_K_M + imatrix | 42 | 274 | 19.1 | 47.8 | 42.1 |
| Q3_K_M + imatrix | 65 | 329 | 27.6 | 53.6 | 46.0 |
| Q4_0 | 62 | 375 | 28.1 | 52.8 | 47.5 |
| Q2_K + imatrix | 67 | 349 | 27.4 | 56.9 | 48.4 |

![Throughput](reports/figures/throughput.png)

* **Generation is memory-bound.** Going from fp16 to Q4_K_M + imatrix makes generation 2.5×
  faster at 4 threads, while prompt processing (compute-bound) barely changes at 8 threads.
* **4 threads beat 8 for generation** on every file. Memory bandwidth is already saturated
  at about 4 threads, and more threads only add synchronisation per token.
* Prompt processing at 8 threads was noisy. The official q4_k_m and the own Q4_K_M are the
  same size and type but measured 181 and 267 tokens/s. Generation and single-thread rates
  agreed between equivalent files (official vs own q8_0: 21.3 vs 21.5 tokens/s on one
  thread), so compare those.

### What an app sees (llama-server, 4 threads)

| File | Load (s) | Time to first token, median (ms) | Decode (tokens/s) | Peak memory (MiB) |
|---|---:|---:|---:|---:|
| fp16 | 2.42 | 124 | 19.1 | 1,061 |
| q8_0 (official) | 1.88 | 94 | 35.9 | 619 |
| Q4_K_M + imatrix | 1.41 | 112 | 45.1 | 522 |
| Q3_K_M + imatrix | 1.41 | 89 | 50.3 | 631 |
| Q4_0 + imatrix | 1.43 | 83 | 51.4 | 635 |
| Q2_K + imatrix | 1.35 | 96 | 53.1 | 572 |

Every variant answers within about 0.1 s and decodes faster than people read.
Peak memory is the process's peak working set: weights, a 2,048-token KV cache and compute
buffers. It does not follow file size. llama.cpp's CPU backend repacks some formats into an
AVX2-friendly layout at load time, among them q4_0, which the low-bit files fall back to. On this machine Q4_K_M has
the smallest footprint.

**Recommendation for this model on a laptop CPU:** Q4_K_M with an importance matrix, 4
threads: 469 MiB file, 522 MiB in memory, 45 tokens/s, KL divergence 0.027 from fp16.

## Where the numbers come from

Every step writes a tracked file under `reports/results/`; `report` turns them into
[reports/summary.md](reports/summary.md) and the figures. The steps need the llama.cpp
binaries and the GGUF files (see [Reproduce](#reproduce)). Percentages and ratios in the text
("30% lower", "2.5× faster", "39% of the fp16 size") are computed from values in these files.

| README section | Command | Output file |
|---|---|---|
| Quality vs size: size, perplexity, KLD, same top token | `python -m ondevllm.cli quality` | [reports/results/quality.csv](reports/results/quality.csv) |
| Quality vs size: bits / weight; fallback tensors and types | `python -m ondevllm.cli bits` (reads the `llama-quantize` logs in `data/logs/` that `python -m ondevllm.cli quantize` writes) | [reports/results/bits_per_weight.csv](reports/results/bits_per_weight.csv), [reports/results/fallback_types.csv](reports/results/fallback_types.csv) |
| Embedding and output share of the weights; llama.cpp commit | `python -m ondevllm.cli bits` | [reports/results/quantize_summary.json](reports/results/quantize_summary.json) |
| Throughput table and findings | `python -m ondevllm.cli speed` | [reports/results/speed.csv](reports/results/speed.csv) |
| What an app sees (load, median time to first token, median decode rate, peak memory) | `python -m ondevllm.cli latency`, aggregated by `python -m ondevllm.cli report` | per request: [reports/results/latency.csv](reports/results/latency.csv); aggregated: [reports/summary.md](reports/summary.md) |
| File sizes and hashes, llama.cpp release tag, CPU and OS | `python -m ondevllm.cli report` | [reports/results/run_metadata.json](reports/results/run_metadata.json) |

## Reproduce

```bash
pip install -e ".[dev]"
# llama.cpp b12909 binaries in ../upstream/llm/bin and the official GGUF files in
# ../upstream/llm/models (or set LLAMA_BIN / LLAMA_MODELS)
python -m ondevllm.cli all      # fetch text, quantize, bits, quality, speed, latency, report
pytest -q
```

Steps are resumable: each writes its result and is skipped if the result exists (`bits`
rewrites its files whenever the quantize logs are present). The fp16 logits for the KL
divergence take several GB while the quality step runs and are deleted afterwards. File hashes
of every model used are in `reports/results/run_metadata.json`.

## Limitations

* One model (0.5B parameters), one machine, one llama.cpp build. The fallback effect above is
  specific to models whose hidden size is not a multiple of 256.
* Perplexity and KL divergence on WikiText-2 measure general language modelling, not task
  accuracy. For telecom question answering at the same quantization levels, see
  [telecom-llm-evaluation](https://github.com/waveweaver/telecom-llm-evaluation).
* Windows working-set numbers include memory-mapped weight pages, so they are an upper bound
  on resident memory.

## Authorship

Designed, built and maintained by Harsha Guntaka ([@waveweaver](https://github.com/waveweaver)).
Upstream code, datasets and models are credited in [ATTRIBUTION.md](ATTRIBUTION.md); see also
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

Code: MIT ([LICENSE](LICENSE)). Qwen2.5 models: Apache-2.0. WikiText-2: CC BY-SA 3.0. Neither
is redistributed here. llama.cpp: MIT.
