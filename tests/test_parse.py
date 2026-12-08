from pathlib import Path

import pytest

from ondevllm import parse

FIX = Path(__file__).parent / "fixtures"


def test_kl_divergence_block():
    r = parse.kl_divergence((FIX / "kld_q4_k_m.txt").read_text(encoding="utf-8"))
    assert r["mean_kld"] == pytest.approx(0.031805)
    assert r["ppl"] == pytest.approx(13.983466)
    assert r["ppl_base"] == pytest.approx(13.286634)
    assert r["same_top_p_pct"] == pytest.approx(92.549)
    assert r["kld_p99"] == pytest.approx(0.23367)
    assert r["median_kld"] == pytest.approx(0.018784)
    assert r["mean_dp_pct"] == pytest.approx(-0.904)
    assert r["rms_dp_pct"] == pytest.approx(4.724)


def test_kld_ignores_ratio_rows():
    # "Mean PPL(Q)/PPL(base)" must not overwrite "Mean PPL(Q)"
    r = parse.kl_divergence((FIX / "kld_q4_k_m.txt").read_text(encoding="utf-8"))
    assert r["ppl"] > 10


def test_perplexity_final_estimate():
    assert parse.perplexity((FIX / "ppl.txt").read_text(encoding="utf-8")) == (13.4305, 1.52067)


def test_missing_summary_raises():
    with pytest.raises(ValueError):
        parse.kl_divergence("no summary here")
    with pytest.raises(ValueError):
        parse.perplexity("")


def test_quantize_log():
    # lines copied from a llama-quantize log
    r = parse.quantize_log((FIX / "quantize.txt").read_text(encoding="utf-8"))
    assert (r["build"], r["commit"]) == ("12909", "04586184c")
    assert r["bits_per_weight"] == pytest.approx(5.1953)
    assert [f[2] for f in r["fallbacks"]] == ["q4_0", "q5_0"]
    assert r["shapes"] == {"output.weight": [896, 151936], "output_norm.weight": [896]}
