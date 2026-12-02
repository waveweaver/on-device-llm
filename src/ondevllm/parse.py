"""Parsers for llama.cpp tool output (kept separate so they can be unit tested)."""

from __future__ import annotations

import re

_PPL = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")
_KLD_ROW = re.compile(r"^(Mean\s+KLD|Mean PPL\(Q\)|Mean PPL\(base\)|Same top p|99\.0%\s+KLD|"
                      r"Median\s+KLD|RMS Δp|Mean\s+Δp)\s*:\s*([-0-9.]+)", re.M)


def perplexity(text: str) -> tuple[float, float]:
    m = _PPL.search(text)
    if not m:
        raise ValueError("no final perplexity estimate in output")
    return float(m.group(1)), float(m.group(2))


def kl_divergence(text: str) -> dict[str, float]:
    """Summary block printed by `llama-perplexity --kl-divergence`."""
    keys = {"Mean KLD": "mean_kld", "Mean PPL(Q)": "ppl", "Mean PPL(base)": "ppl_base",
            "Same top p": "same_top_p_pct",
            "99.0% KLD": "kld_p99", "Median KLD": "median_kld", "RMS Δp": "rms_dp_pct",
            "Mean Δp": "mean_dp_pct"}
    out = {}
    for k, v in _KLD_ROW.findall(text):
        out[keys[re.sub(r"\s+", " ", k)]] = float(v)
    if "mean_kld" not in out:
        raise ValueError("no KL-divergence summary in output")
    return out
