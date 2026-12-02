"""Pinned inputs: llama.cpp build, models and evaluation text."""

from __future__ import annotations

import os
from pathlib import Path

LLAMA_CPP_BUILD = "b12909"  # prebuilt win-cpu-x64 release from ggml-org/llama.cpp
HF_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"  # Apache-2.0
OFFICIAL = {  # files published by the Qwen team
    "fp16": "qwen2.5-0.5b-instruct-fp16.gguf",
    "q8_0": "qwen2.5-0.5b-instruct-q8_0.gguf",
    "q4_k_m": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "q2_k": "qwen2.5-0.5b-instruct-q2_k.gguf",
}
# Quantizations made here from the fp16 file, each with and without an importance matrix
OWN_TYPES = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]

WIKITEXT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/"
WIKITEXT_FILES = {"test": "test-00000-of-00001.parquet",
                  "train": "train-00000-of-00001.parquet"}

CTX = 512  # perplexity context
PPL_CHUNKS = 40  # 40 x 512 = 20,480 tokens of the WikiText-2 test set (fp16 logits: ~3 GB)
IMATRIX_CHUNKS = 100  # calibration text: first 100 x 512 tokens of WikiText-2 *train*
THREADS = [1, 4, 8]


def bin_dir() -> Path:
    return Path(os.environ.get("LLAMA_BIN", "../upstream/llm/bin"))


def models_dir() -> Path:
    return Path(os.environ.get("LLAMA_MODELS", "../upstream/llm/models"))


def exe(name: str) -> str:
    p = bin_dir() / (name + (".exe" if os.name == "nt" else ""))
    return str(p)
