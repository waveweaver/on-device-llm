"""``python -m ondevllm.cli <step>``: fetch | quantize | bits | quality | speed | latency | report |
all"""

from __future__ import annotations

import sys

from . import config as C
from . import pipeline as P


def main(argv: list[str] | None = None) -> None:
    step = (argv or sys.argv[1:] or ["all"])[0]
    fp16 = C.models_dir() / C.OFFICIAL["fp16"]
    if step in ("fetch", "quantize", "quality", "all"):
        text = P.fetch_text()
    if step in ("quantize", "all"):
        P.quantize_all(fp16, P.imatrix(fp16, text["train"]))
    if step in ("bits", "all"):
        P.bit_widths()
    models = P.all_models()
    if step in ("quality", "all"):
        P.quality(models, text["test"], fp16)
    if step in ("speed", "all"):
        P.speed(models)
    if step in ("latency", "all"):
        P.latency({k: v for k, v in models.items() if k in LATENCY_MODELS})
    if step in ("report", "all"):
        from .report import main as report

        P.metadata(models)
        report()


# Interactive latency only for the files someone would ship (one per precision level)
LATENCY_MODELS = ["qwen-fp16", "qwen-q8_0", "qwen-q4_k_m", "own-q4_k_m-imat", "own-q4_0-imat",
                  "own-q3_k_m-imat", "qwen-q2_k", "own-q2_k-imat"]

if __name__ == "__main__":
    main()
