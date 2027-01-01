"""Mixture-of-experts models: one token reads only the experts it is routed to.

Up to 0.2.5 every expert was counted as read for every token, so the ceiling came out too
low and `diagnose` could call decode memory-bound when it was not. llama.cpp keeps the
experts of a layer in one tensor per projection, expert number last, and multiplies by
``expert_used_count`` slices of it (ggml_mul_mat_id). The files here are synthetic and have
the tensor names of real ones.
"""

import json
import os
import shutil
import struct

import pytest
from test_inspect_remote import _string, build_gguf
from test_per_layer_embedding import (  # noqa: F401 (fake_bench is a fixture)
    fake_bench,
    measure,
    nbytes,
)

from llama_roofline import __version__, cli, gguf, inspection, report, roofline

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
F32, Q4_0, Q8_0, I8 = 0, 2, 8, 24

EMBED = ("token_embd.weight", [64, 512], Q8_0)
HEAD = ("output.weight", [64, 512], Q8_0)
READ = [("blk.0.attn_q.weight", [64, 64], Q4_0), ("blk.0.ffn_gate_inp.weight", [64, 8], F32),
        ("blk.0.exp_probs_b.bias", [8], F32)]
SHARED = [("blk.0.ffn_gate_shexp.weight", [64, 128], Q4_0),
          ("blk.0.ffn_down_shexp.weight", [128, 64], Q4_0)]
EXPERTS = [("blk.0.ffn_gate_exps.weight", [64, 512, 8], Q4_0),
           ("blk.0.ffn_up_exps.weight", [64, 512, 8], Q4_0),
           ("blk.0.ffn_down_exps.weight", [512, 64, 8], Q8_0)]
MOE = [EMBED, HEAD] + READ + SHARED + EXPERTS
ALL_READ = nbytes(HEAD, *READ, *SHARED, *EXPERTS)
ONE_TOKEN = nbytes(HEAD, *READ, *SHARED) + nbytes(*EXPERTS) // 4  # 2 of 8

ARCH = (("general.architecture", "qwen3moe"), ("general.file_type", 2))
COUNT = ("qwen3moe.expert_count", 8)
USED = ("qwen3moe.expert_used_count", 2)


def write(tmp_path, tensors=MOE, keys=(COUNT, USED), name="moe.gguf"):
    p = tmp_path / name
    p.write_bytes(build_gguf(tensors, kv=ARCH + tuple(keys)))
    return str(p)


def flat(text):
    return " ".join(text.split())


def text_of(path, peak_bw=1.0):
    return flat(inspection.render_text(cli.inspect_model(path), __version__, peak_bw=peak_bw))


# ------------------------------------------------------------------------------ inspect

def test_inspect_counts_the_routed_experts_and_every_shared_tensor(tmp_path, capsys):
    path = write(tmp_path)
    assert ONE_TOKEN < ALL_READ / 2
    assert cli.main(["inspect", path, "--json", "--peak-bw", "1"]) == 0
    (m,) = json.loads(capsys.readouterr().out)["models"]
    assert m["streamed_bytes"] == ONE_TOKEN
    assert m["ceiling_tok_s"] == pytest.approx(1e9 / ONE_TOKEN)
    assert m["total_tensor_bytes"] == nbytes(*MOE)
    assert m["head_share_pct"] == pytest.approx(100 * nbytes(HEAD) / ONE_TOKEN)
    assert m["is_moe"] is True
    assert m["experts"] == {
        "count": 8, "used": 2, "bytes": nbytes(*EXPERTS), "bytes_read": nbytes(*EXPERTS) // 4,
        "estimate": False, "reason": None, "bytes_per_token_all_experts": ALL_READ}


def test_inspect_text_gives_a_ceiling_that_is_an_upper_bound(tmp_path):
    text = text_of(write(tmp_path))
    assert f"{1e9 / ONE_TOKEN:.1f} tok/s at 1 GB/s, an upper bound on decode" in text
    assert f"{1e9 / ALL_READ:.1f} tok/s" not in text
    assert "a token uses 2 of 8 in each layer" in text
    assert "the per-token figure is an upper bound" not in text
    assert "CPU cache" in text  # what the bound depends on


def test_the_merged_gate_up_tensor_and_the_biases_are_routed_too(tmp_path):
    experts = [("blk.0.ffn_gate_up_exps.weight", [64, 1024, 8], Q4_0),
               ("blk.0.ffn_down_exps.weight", [512, 64, 8], Q8_0),
               ("blk.0.ffn_down_exps.bias", [64, 8], F32)]
    read = [HEAD, ("blk.0.ffn_norm_exps.weight", [64], F32)]
    r = cli.inspect_model(write(tmp_path, [EMBED] + read + experts))
    assert r["streamed_bytes"] == nbytes(*read) + nbytes(*experts) // 4


def test_files_from_before_the_experts_were_merged(tmp_path):
    # The first Mixtral files hold one tensor per expert: blk.0.ffn_up.0 to blk.0.ffn_up.7.
    each = [(f"blk.0.ffn_{w}.{e}.weight", [64, 64], Q4_0) for w in ("gate", "down", "up")
            for e in range(8)]
    r = cli.inspect_model(write(tmp_path, [EMBED, HEAD] + each))
    assert r["streamed_bytes"] == nbytes(HEAD) + nbytes(*each) // 4
    r = cli.inspect_model(write(tmp_path, [EMBED, HEAD] + each[:-1]))
    assert r["streamed_bytes"] is None and "blk.0.ffn_up" in r["experts"]["reason"]


def test_a_split_model_is_counted_over_all_its_parts(tmp_path, fake_bench):  # noqa: F811
    first = write(tmp_path, [EMBED] + READ + EXPERTS[:1], name="m-00001-of-00002.gguf")
    # Only the first part carries the model's metadata.
    (tmp_path / "m-00002-of-00002.gguf").write_bytes(
        build_gguf([HEAD] + SHARED + EXPERTS[1:], kv=()))
    assert cli.inspect_model(first)["streamed_bytes"] == ONE_TOKEN
    for command in ("run", "diagnose"):  # both count the embedding table of a split model
        model = measure(tmp_path, command, first)
        assert model["bytes_per_token"] == ONE_TOKEN + nbytes(EMBED), command


def test_prediction_layers_come_off_once(tmp_path, fake_bench):  # noqa: F811
    nextn = [("blk.1.nextn.eh_proj.weight", [128, 64], Q8_0)] + [
        (n.replace("blk.0", "blk.1"), d, t) for n, d, t in EXPERTS]
    path = write(tmp_path, MOE + nextn)
    r = cli.inspect_model(path)
    assert r["nextn_bytes"] == nbytes(*nextn)
    assert r["streamed_bytes"] == ONE_TOKEN
    assert measure(tmp_path, "run", path)["bytes_per_token"] == ONE_TOKEN + nbytes(EMBED)
    # A draft model is made of such layers only, and is routed like any other.
    r = cli.inspect_model(write(tmp_path, [EMBED, HEAD] + nextn, name="mtp.gguf"))
    assert r["streamed_bytes"] == nbytes(HEAD, nextn[0]) + nbytes(*EXPERTS) // 4


def _with_array(tmp_path, values, tensors):
    """expert_used_count as an int32 array, one number per layer."""
    data = build_gguf(tensors, kv=ARCH + (COUNT, USED))
    plain = _string(USED[0]) + struct.pack("<II", 4, USED[1])
    array = (_string(USED[0]) + struct.pack("<IIQ", 9, 5, len(values))
             + struct.pack(f"<{len(values)}i", *values))
    assert data.count(plain) == 1
    path = tmp_path / "layers.gguf"
    path.write_bytes(data.replace(plain, array))
    return str(path)


def test_layers_can_use_different_numbers_of_experts(tmp_path):
    second = [(n.replace("blk.0", "blk.1"), d, t) for n, d, t in EXPERTS]
    tensors = [EMBED, HEAD] + EXPERTS + second + [("blk.2.attn_q.weight", [64, 64], Q4_0)]
    path = _with_array(tmp_path, [1, 4, 0], tensors)  # layer 2 has no experts
    r = cli.inspect_model(path)
    assert r["experts"]["used"] == [1, 4]
    assert r["streamed_bytes"] == nbytes(HEAD, tensors[-1]) + nbytes(*EXPERTS) * 5 // 8
    assert "a token uses 1 to 4 of 8, depending on the layer" in text_of(path)
    for values in ([1], [1, 0, 0], [1, 9, 0]):  # too short, none, more than there are
        r = cli.inspect_model(_with_array(tmp_path, values, tensors))
        assert r["streamed_bytes"] is None and r["experts"]["reason"], values


def test_experts_packed_to_different_sizes_give_an_estimate(tmp_path):
    # kaiLLM files: one stream per layer and projection, its experts of unequal length.
    packed = [("blk.0.ffn_gate_up_exps.itq.stream", [80000], I8),
              ("blk.0.ffn_down_exps.itq.stream", [40000], I8)]
    beside = [("blk.0.ffn_down_exps.itq.su", [512], I8),
              ("blk.0.ffn_down_exps.itq.wscale", [8], F32)]
    scale = ("blk.0.ffn_down_exps.itq.post_output_scale", [64, 8], F32)
    path = write(tmp_path, [EMBED, HEAD, scale] + beside + packed)
    r = cli.inspect_model(path)
    assert r["streamed_bytes"] == nbytes(HEAD, *beside) + 30000 + nbytes(scale) // 4
    assert r["experts"]["estimate"] is True
    text = text_of(path)
    assert "an estimate, not an upper bound" in text
    assert "an upper bound on decode" not in text


# ------------------------------------------------------------------- what is not known

UNKNOWN = {
    "no-used-count": (MOE, (COUNT,), "qwen3moe.expert_used_count"),
    "no-count": (MOE, (USED,), "qwen3moe.expert_count"),
    "neither": (MOE, (), "qwen3moe.expert_count"),
    "zero-used": (MOE, (COUNT, (USED[0], 0)), "qwen3moe.expert_used_count"),
    "more-used-than-there-are": (MOE, (COUNT, (USED[0], 9)), "qwen3moe.expert_used_count"),
    "count-and-shape-differ": (MOE, ((COUNT[0], 16), USED), "blk.0.ffn_gate_exps.weight"),
    "another-layout": (MOE + [("blk.0.ffn_up_chexps.weight", [64, 64, 4], Q4_0)],
                       (COUNT, USED), "blk.0.ffn_up_chexps.weight"),
    "no-expert-tensors": ([EMBED, HEAD] + READ, (COUNT, USED), "8 experts"),
}


@pytest.mark.parametrize("tensors,keys,names", UNKNOWN.values(), ids=UNKNOWN.keys())
def test_without_usable_metadata_there_is_no_figure_and_no_ceiling(
        tmp_path, tensors, keys, names, capsys):
    path = write(tmp_path, tensors, keys)
    text = text_of(path)
    assert "tok/s" not in text and "upper bound" not in text
    assert "mixture-of-experts" in text and names in text
    assert "at most" in text
    assert cli.main(["inspect", path, "--json", "--peak-bw", "1"]) == 0
    (m,) = json.loads(capsys.readouterr().out)["models"]
    assert m["streamed_bytes"] is None and "ceiling_tok_s" not in m
    assert m["is_moe"] is True and names in m["experts"]["reason"]


@pytest.mark.parametrize("command", ["diagnose", "run"])
def test_without_usable_metadata_there_is_no_verdict(tmp_path, fake_bench, capsys,  # noqa: F811
                                                     command):
    path = write(tmp_path, keys=(COUNT,))
    # The bandwidth at which 0.2.5 said 90% of the ceiling.
    model, out, md = diagnose(tmp_path, capsys, path, 10 * ALL_READ / 0.9e9, command)
    assert model["bytes_per_token"] is None and "bw_util_pct" not in model
    for text in (out, md):
        assert "memory-bandwidth-bound" not in text and "memory-bound" not in text.replace(
            "IS YOUR DECODE MEMORY-BOUND?", "")
        assert "ceiling on this machine is about" not in text
        assert "qwen3moe.expert_used_count" in text
        assert "every model failed" not in text.lower()
        assert "--skip-membw" not in text  # the ceiling was measured; that is not the reason
    (row,) = [x for x in report._model_table({"models": [dict(model, ok=True)]}) if " moe " in x]
    assert row.split()[-2:] == ["-", "-"] and "?" in row


def test_a_dense_model_has_none_of_this(tmp_path):
    for keys in ((), ((COUNT[0], 0),), ((COUNT[0], 0), (USED[0], 0))):
        path = write(tmp_path, [EMBED, HEAD] + READ[:1], keys)
        r = cli.inspect_model(path)
        assert "experts" not in r and r["is_moe"] is False
        assert "experts" not in cli.new_model_entry(path)
        assert "expert" not in text_of(path)
        assert "experts" not in gguf.streamed_bytes(r["tensors"])


# ----------------------------------------------------------------------------- measured

def diagnose(tmp_path, capsys, path, peak_bw, command="diagnose"):
    """(the model's entry, the terminal report, the Markdown report) at 10 tok/s."""
    out = tmp_path / "out"
    models = ["--models", path, "--no-plot"] if command == "run" else [path]
    assert cli.main([command, *models, "--threads", "1", "--quiet", "--peak-bw",
                     str(peak_bw), "--out", str(out)]) == 0
    name = "roofline" if command == "run" else "diagnosis"
    md = "report.md" if command == "run" else "diagnosis.md"
    with open(out / f"{name}.json", encoding="utf-8") as f:
        (model,) = json.load(f)["analysis"]["models"]
    return model, flat(capsys.readouterr().out), flat((out / md).read_text(encoding="utf-8"))


def test_diagnose_does_not_call_a_moe_model_memory_bound_when_it_is_not(
        tmp_path, fake_bench, capsys):  # noqa: F811
    peak = 10 * ALL_READ / 0.9e9  # 0.2.5 said 90%
    model, out, md = diagnose(tmp_path, capsys, write(tmp_path), peak)
    share = 90.0 * ONE_TOKEN / ALL_READ
    assert share < 40
    assert model["bytes_per_token"] == ONE_TOKEN
    assert model["bw_util_pct"] == pytest.approx(share)
    for text in (out, md):
        assert "Yes. Decode is memory-bandwidth-bound" not in text
        assert f"No. Decode is using only {share:.0f}%" in text
        assert f"about {peak * 1e9 / ONE_TOKEN:.0f} tok/s" in text
        assert "only the routed share of the expert tensors is counted" in text
        assert "never moves during generation" not in text  # the next token uses others


def test_diagnose_still_says_yes_when_it_is(tmp_path, fake_bench, capsys):  # noqa: F811
    _, out, md = diagnose(tmp_path, capsys, write(tmp_path), 10 * ONE_TOKEN / 0.9e9)
    for text in (out, md):
        assert "Yes. Decode is memory-bandwidth-bound, at 90%" in text


def test_run_and_file_bytes_take_the_unused_experts_off(tmp_path, fake_bench):  # noqa: F811
    path = write(tmp_path)
    for command, extra in (("run", ()), ("diagnose", ("--file-bytes",))):
        model = measure(tmp_path, command, path, *extra)
        assert model["bytes_per_token"] == ONE_TOKEN + nbytes(EMBED)
        assert model["bytes_source"].endswith("less the experts a token does not use")
        assert model["bw_util_pct"] == pytest.approx(10 * model["bytes_per_token"] / 1e8)


def test_advise_measure_uses_the_same_bytes(tmp_path, fake_bench, capsys):  # noqa: F811
    paths = [write(tmp_path, name="a.gguf"), write(tmp_path, keys=(COUNT,), name="b.gguf")]
    out, md = tmp_path / "advise.json", tmp_path / "advise.md"
    assert cli.main(["advise", "--measure", "--models", *paths, "--threads-sweep", "1",
                     "--json", str(out), "--markdown", str(md)]) == 0
    a, b = json.loads(out.read_text(encoding="utf-8"))["measured"]
    assert a["streamed_GBs"] == pytest.approx(10.0 * ONE_TOKEN / 1e9)
    assert b["streamed_GBs"] is None
    assert "qwen3moe.expert_used_count" in capsys.readouterr().out
    (row,) = [x for x in md.read_text(encoding="utf-8").splitlines() if x.startswith("| b ")]
    assert row.endswith("| - | - |")


def test_a_moe_model_whose_tensor_table_cannot_be_read_gets_no_figure(tmp_path, fake_bench,  # noqa: F811
                                                                     monkeypatch):
    path = write(tmp_path)

    def fail(p):
        raise cli.InspectError("unreadable")
    monkeypatch.setattr(cli, "_read_local", fail)
    entry = cli.new_model_entry(path)
    assert cli.resident_bytes(entry)[0] is None and entry["experts"]["reason"]


def moe(name, size, toks, **extra):
    return {"name": name, "bytes_per_token": size, "is_moe": True,
            "runs": [{"threads": 4, "decode_ts": toks}], **extra}


def test_models_with_experts_are_never_fitted():
    known = {"count": 8, "used": 2, "estimate": False, "reason": None}
    a = roofline.analyze([moe("a", 1e9, 10.0, experts=known),
                          moe("b", 2e9, 5.0, experts=known)], 14.0)
    assert a["fit"] is None and a["n_models_ok"] == 2
    assert not any("only one model" in w or "same number of bytes" in w for w in a["warnings"])
    # Two files can differ in size one way and in what a token reads the other way.
    text = flat(report.render({"analysis": a, "system": {}}))
    assert "a reads 2.00x fewer bytes per token than b and decodes 2.00x faster" in text


def test_run_does_not_say_that_a_moe_model_waits_on_memory():
    runs = [{"threads": n, "decode_ts": v, "prefill_ts": 1.0} for n, v in ((1, 10.0), (4, 5.0))]
    a = roofline.analyze([dict(moe("m", 1e9, 10.0), runs=runs)], 90.0)
    text = flat(report.render({"analysis": a, "system": {}}))
    assert "Best decode thread count: 1." in text and "waiting on memory" not in text


def test_no_figure_is_drawn_without_bytes_per_token(tmp_path, capsys):
    a = roofline.analyze([moe("x", None, 5.0, experts={"estimate": False, "reason": "why"})], 9.0)
    (tmp_path / "r.json").write_text(json.dumps({"analysis": a, "system": {}}))
    assert cli.main(["report", str(tmp_path / "r.json"), "--plot", str(tmp_path / "p.png")]) == 1
    assert "no figure" in capsys.readouterr().err


def test_an_estimate_is_called_one():
    a = roofline.analyze([moe("packed", 1e9, 10.0, experts={
        "count": 8, "used": 2, "estimate": True, "reason": None})], 11.0)
    results = {"analysis": a, "system": {}}
    for text in (report.render_diagnosis(results), report.render_diagnosis_markdown(results),
                 report.render(results), report.render_markdown(results)):
        assert "the bytes per token of packed are an estimate" in flat(text)


# ------------------------------------------------------------------------- old results

OLD = ["diagnosis-moe-0.2.5.json", "roofline-moe-0.2.5.json"]


@pytest.mark.parametrize("name", OLD)
@pytest.mark.parametrize("flags", [[], ["--reanalyze"]], ids=["report", "reanalyze"])
def test_an_old_moe_result_asks_for_a_new_measurement(tmp_path, name, flags, capsys):
    saved = shutil.copy(os.path.join(DATA, name), tmp_path / "r.json")
    for _ in range(2):
        assert cli.main(["report", str(saved)] + flags) == 0
        out = flat(capsys.readouterr().out)
        assert "measure again" in out and "measured with llama-roofline 0.2.5" in out
        assert "every expert" in out and "moe (qwen3moe)" in out
        assert "dense" not in out.split("measure again")[1].split("does not correct")[0]
    md = tmp_path / "r.md"
    assert cli.main(["report", str(saved), "--markdown", str(md)]) == 0
    assert "every expert" in md.read_text(encoding="utf-8")
    assert "every expert" in capsys.readouterr().err


@pytest.mark.parametrize("name", OLD)
def test_an_old_moe_result_gives_no_verdict(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        results = json.load(f)
    results["analysis"]["models"] = [
        m for m in results["analysis"]["models"] if m["is_moe"]]
    for render in (report.render_diagnosis, report.render_diagnosis_markdown):
        text = flat(render(results))
        assert "memory-bandwidth-bound" not in text
        assert "counted every expert as read" in text


def test_a_new_result_does_not_ask_for_another(tmp_path, fake_bench, capsys):  # noqa: F811
    for command, name in (("diagnose", "diagnosis.json"), ("run", "roofline.json")):
        measure(tmp_path, command, write(tmp_path))
        capsys.readouterr()
        assert cli.main(["report", str(tmp_path / f"out-{command}0" / name),
                         "--reanalyze"]) == 0
        assert "measure again" not in capsys.readouterr().out
