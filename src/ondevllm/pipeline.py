"""Steps of the study. Each step writes its result to data/ or reports/results/ and is skipped
when its output already exists, so an interrupted run can be resumed."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path

import pandas as pd

from . import config as C
from . import parse

DATA = Path("data")
RES = Path("reports/results")


def _run(args: list[str], log: Path) -> str:
    log.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + "\n" + p.stderr
    log.write_text(" ".join(args) + "\n\n" + out, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"{args[0]} failed ({p.returncode}); see {log}")
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- data
def fetch_text() -> dict[str, Path]:
    """WikiText-2 raw (CC BY-SA 3.0) as plain text files, the format llama.cpp expects."""
    out = {}
    for split, name in C.WIKITEXT_FILES.items():
        txt = DATA / f"wikitext2-{split}.txt"
        if not txt.exists():
            pq = DATA / name
            DATA.mkdir(exist_ok=True)
            urllib.request.urlretrieve(C.WIKITEXT + name, pq)
            txt.write_text("".join(pd.read_parquet(pq).text), encoding="utf-8")
        out[split] = txt
    return out


# ---------------------------------------------------------------- quantization
def imatrix(fp16: Path, train_txt: Path) -> Path:
    out = DATA / "imatrix-wikitext2-train.gguf"
    if not out.exists():
        _run([C.exe("llama-imatrix"), "-m", str(fp16), "-f", str(train_txt), "-o", str(out),
              "-c", str(C.CTX), "--chunks", str(C.IMATRIX_CHUNKS), "-t", "8"],
             DATA / "logs" / "imatrix.log")
    return out


def quantize_all(fp16: Path, imat: Path) -> dict[str, Path]:
    """Our own quantizations of the fp16 file, without and with the importance matrix."""
    qdir = DATA / "quantized"
    qdir.mkdir(parents=True, exist_ok=True)
    made = {}
    for t in C.OWN_TYPES:
        for use_imat in (False, True):
            name = f"own-{t.lower()}" + ("-imat" if use_imat else "")
            out = qdir / f"{name}.gguf"
            if not out.exists():
                args = [C.exe("llama-quantize")] + (["--imatrix", str(imat)] if use_imat else [])
                _run(args + [str(fp16), str(out), t, "8"], DATA / "logs" / f"quantize-{name}.log")
            made[name] = out
    return made


def all_models() -> dict[str, Path]:
    m = {f"qwen-{k}": C.models_dir() / f for k, f in C.OFFICIAL.items()}
    m.update({p.stem: p for p in sorted((DATA / "quantized").glob("*.gguf"))})
    return m


def bit_widths(log_dir: Path = DATA / "logs") -> pd.DataFrame:
    """Actual bit widths of the own quantizations, from the `llama-quantize` logs that
    `quantize_all` writes (data/logs/quantize-own-*.log). Writes bits_per_weight.csv (bits per
    weight and number of fallback tensors per file), fallback_types.csv (requested -> actual
    type, tensor counts) and quantize_summary.json (llama.cpp build and the weight counts of
    the fp16 input's embedding and output tensors)."""
    logs = sorted(log_dir.glob("quantize-own-*.log"))
    if not logs:
        if (RES / "bits_per_weight.csv").exists():  # resumed run without the logs
            return pd.read_csv(RES / "bits_per_weight.csv")
        raise FileNotFoundError(f"no quantize logs in {log_dir}; run the quantize step first")
    rows, fb_rows, summary = [], [], {}
    for log in logs:
        name = log.stem.removeprefix("quantize-")
        r = parse.quantize_log(log.read_text(encoding="utf-8"))
        rows.append({"file": name, "bits_per_weight": r["bits_per_weight"],
                     "fallback_tensors": len(r["fallbacks"])})
        counts: dict[tuple[str, str], int] = {}
        for _, req, got in r["fallbacks"]:
            counts[(req, got)] = counts.get((req, got), 0) + 1
        fb_rows += [{"file": name, "requested_type": req, "fallback_type": got, "tensors": n}
                    for (req, got), n in sorted(counts.items())]
        if not summary:  # every log lists the same fp16 input tensors
            shapes = r["shapes"]
            n = {k: math.prod(v) for k, v in shapes.items()}
            total = sum(n.values())
            emb, out = n.get("token_embd.weight", 0), n.get("output.weight", 0)
            summary = {"llama_cpp_build": r["build"], "llama_cpp_commit": r["commit"],
                       "input_tensors": len(n), "input_weights": total,
                       "token_embd_shape": shapes.get("token_embd.weight"),
                       "token_embd_weights": emb, "output_weights": out,
                       "token_embd_share": emb / total,
                       "token_embd_plus_output_share": (emb + out) / total}
    RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "bits_per_weight.csv", index=False, lineterminator="\n")
    pd.DataFrame(fb_rows).to_csv(RES / "fallback_types.csv", index=False, lineterminator="\n")
    with open(RES / "quantize_summary.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2) + "\n")
    return df


# ---------------------------------------------------------------- quality
def quality(models: dict[str, Path], test_txt: Path, fp16: Path) -> pd.DataFrame:
    """Perplexity on WikiText-2 test and KL divergence of each model's next-token distribution
    from the fp16 model's, over the same PPL_CHUNKS x CTX tokens."""
    out = RES / "quality.csv"
    if out.exists():
        return pd.read_csv(out)
    base = DATA / "fp16-logits.bin"
    common = ["-f", str(test_txt), "-c", str(C.CTX), "--chunks", str(C.PPL_CHUNKS), "-t", "8"]
    if not base.exists():
        _run([C.exe("llama-perplexity"), "-m", str(fp16), *common,
              "--kl-divergence-base", str(base)], DATA / "logs" / "ppl-fp16-base.log")
    rows = []
    for name, path in models.items():
        log = DATA / "logs" / f"ppl-{name}.log"
        txt = _run([C.exe("llama-perplexity"), "-m", str(path), "-c", str(C.CTX), "-t", "8",
                    "--chunks", str(C.PPL_CHUNKS), "--kl-divergence-base", str(base),
                    "--kl-divergence"], log)
        r = {"model": name, "file_mib": path.stat().st_size / 2**20, **parse.kl_divergence(txt)}
        rows.append(r)
        print(f"quality {name}: PPL {r['ppl']:.3f}, mean KLD {r['mean_kld']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    base.unlink()  # ~3 GB of saved fp16 logits, only needed while scoring
    return df


# ---------------------------------------------------------------- speed
def speed(models: dict[str, Path]) -> pd.DataFrame:
    """llama-bench: prompt processing (pp512) and generation (tg128) throughput, 5 repetitions
    per test, at 1, 4 and 8 threads."""
    out = RES / "speed.csv"
    if out.exists():
        return pd.read_csv(out)
    rows = []
    for name, path in models.items():
        txt = _run([C.exe("llama-bench"), "-m", str(path), "-p", "512", "-n", "128", "-r", "5",
                    "-t", ",".join(map(str, C.THREADS)), "-o", "json"],
                   DATA / "logs" / f"bench-{name}.log")
        js = json.loads(txt[txt.index("["): txt.rindex("]") + 1])
        for t in js:
            rows.append({"model": name, "threads": t["n_threads"],
                         "test": "pp512" if t["n_prompt"] else "tg128",
                         "tok_s": t["avg_ts"], "tok_s_sd": t["stddev_ts"],
                         "cpu": t.get("cpu_info", ""), "build": t.get("build_commit", "")})
        print(f"speed {name} done", flush=True)
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


# ---------------------------------------------------------------- interactive latency
PROMPTS = [
    "Explain what a cyclic prefix does in OFDM in two sentences.",
    "List three causes of packet loss in a Wi-Fi network.",
    "Write a Python function that returns the median of a list.",
    "Summarise the difference between TCP and UDP for a beginner.",
    "What is quantization in machine learning? Answer briefly.",
]


def latency(models: dict[str, Path], port: int = 18080, n_predict: int = 128) -> pd.DataFrame:
    """End-to-end numbers an app would see, through llama-server's streaming API: model load
    time (process start until /health is OK), time to first token, decode rate after the first
    token, and peak working set of the server process. 5 prompts x 3 repeats per model, 4
    threads, greedy decoding."""
    import psutil
    import requests

    out = RES / "latency.csv"
    if out.exists():
        return pd.read_csv(out)
    rows = []
    for name, path in models.items():
        t0 = time.perf_counter()
        proc = subprocess.Popen([C.exe("llama-server"), "-m", str(path), "--port", str(port),
                                 "-t", "4", "-c", "2048", "-np", "1"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{port}"
        try:
            while True:
                try:
                    if requests.get(url + "/health", timeout=1).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited while loading {name}")
                time.sleep(0.05)
            load_s = time.perf_counter() - t0
            ps = psutil.Process(proc.pid)
            for rep in range(3):
                for i, prompt in enumerate(PROMPTS):
                    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
                            "stream": True, "cache_prompt": False}
                    t1 = time.perf_counter()
                    first, n_tok, timings = None, 0, {}
                    with requests.post(url + "/completion", json=body, stream=True,
                                       timeout=300) as r:
                        for line in r.iter_lines():
                            if not line.startswith(b"data: "):
                                continue
                            ev = json.loads(line[6:])
                            if ev.get("content"):
                                n_tok += 1
                                if first is None:
                                    first = time.perf_counter()
                            if ev.get("stop"):
                                timings = ev.get("timings", {})
                                break
                    end = time.perf_counter()
                    rows.append({"model": name, "repeat": rep, "prompt": i,
                                 "load_s": load_s, "ttft_ms": (first - t1) * 1e3,
                                 "decode_tok_s": (n_tok - 1) / (end - first) if n_tok > 1
                                 else float("nan"),
                                 "server_prompt_ms": timings.get("prompt_ms"),
                                 "server_tg_tok_s": timings.get("predicted_per_second"),
                                 "tokens": n_tok})
            rows_m = [r for r in rows if r["model"] == name]
            peak = ps.memory_info().peak_wset / 2**20 if hasattr(ps.memory_info(), "peak_wset") \
                else ps.memory_info().rss / 2**20
            for r in rows_m:
                r["peak_mem_mib"] = peak
            print(f"latency {name}: load {load_s:.2f}s, peak {peak:.0f} MiB", flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def metadata(models: dict[str, Path]) -> None:
    import platform

    meta = {"llama_cpp_build": C.LLAMA_CPP_BUILD, "hf_repo": C.HF_REPO,
            "ctx": C.CTX, "ppl_chunks": C.PPL_CHUNKS, "imatrix_chunks": C.IMATRIX_CHUNKS,
            "machine": platform.processor(), "os": platform.platform(),
            "models": {n: {"file": p.name, "bytes": p.stat().st_size,
                           "sha256": sha256(p)} for n, p in models.items()}}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "run_metadata.json").write_text(json.dumps(meta, indent=2))
