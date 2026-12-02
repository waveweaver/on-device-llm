"""Tables (reports/summary.md) and figures from reports/results/*.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RES = Path("reports/results")
FIG = Path("reports/figures")


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    parts = ["# Results\n"]
    q = pd.read_csv(RES / "quality.csv") if (RES / "quality.csv").exists() else None
    if q is not None:
        q = q.sort_values("file_mib", ascending=False)
        parts += ["## Quality vs fp16 (WikiText-2 test)\n",
                  _md(q[["model", "file_mib", "ppl", "mean_kld", "kld_p99",
                         "same_top_p_pct"]].round(4)), ""]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for imat, g in q.groupby(q.model.str.endswith("-imat")):
            ax.scatter(g.file_mib, g.mean_kld.clip(lower=1e-5),
                       label="own, imatrix" if imat else "own / official, no imatrix")
            for _, r in g.iterrows():
                ax.annotate(r.model.replace("own-", "").replace("qwen-", "official "),
                            (r.file_mib, max(r.mean_kld, 1e-5)), fontsize=6)
        ax.set_yscale("log")
        ax.set_xlabel("file size (MiB)")
        ax.set_ylabel("mean KL divergence from fp16")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "size_vs_kld.png", dpi=150)
        plt.close(fig)
    if (RES / "speed.csv").exists():
        s = pd.read_csv(RES / "speed.csv")
        piv = s.pivot_table(index="model", columns=["test", "threads"], values="tok_s")
        piv.columns = [f"{t} @{n}t" for t, n in piv.columns]
        parts += ["## Throughput (llama-bench, tokens/s)\n",
                  _md(piv.reset_index().round(1)), ""]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for i, test in enumerate(("pp512", "tg128")):
            for m, g in s[s.test == test].groupby("model"):
                ax[i].plot(g.threads, g.tok_s, "o-", label=m)
            ax[i].set_title(test)
            ax[i].set_xlabel("threads")
            ax[i].set_ylabel("tokens/s")
        ax[1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(FIG / "throughput.png", dpi=150)
        plt.close(fig)
    if (RES / "latency.csv").exists():
        lat = pd.read_csv(RES / "latency.csv")
        agg = lat.groupby("model").agg(load_s=("load_s", "first"),
                                       ttft_ms_median=("ttft_ms", "median"),
                                       ttft_ms_p90=("ttft_ms", lambda x: x.quantile(0.9)),
                                       decode_tok_s=("decode_tok_s", "median"),
                                       peak_mem_mib=("peak_mem_mib", "first"))
        parts += ["## Interactive latency (llama-server, 4 threads, 15 requests per model)\n",
                  _md(agg.reset_index().round(2)), ""]
    Path("reports/summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
