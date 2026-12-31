"""Gemma 3n and Gemma 4 E models: the per-layer token embedding is a row lookup.

llama.cpp reads ``per_layer_token_embd.weight`` with ggml_get_rows, one row per token, so
no command may count the whole table as traffic. The files here are synthetic and have
the tensor names of the real ones; their sizes are chosen so each part is easy to tell
apart. What multiplies a matrix (the projections beside the table) must stay counted.
"""

import json

import pytest
from test_inspect_remote import build_gguf

from llama_roofline import __version__, bench, cli, gguf, inspection, report

F32, Q4_0, Q8_0 = 0, 2, 8

EMBED = ("token_embd.weight", [64, 512], Q8_0)
PER_LAYER = ("per_layer_token_embd.weight", [256, 512], Q8_0)
HEAD = ("output.weight", [64, 512], Q8_0)
READ_IN_FULL = [
    ("per_layer_model_proj.weight", [64, 256], F32),
    ("per_layer_proj_norm.weight", [32], F32),
    ("altup_proj.weight", [64, 64, 3], F32),
    ("altup_unembd_proj.weight", [64, 64, 3], F32),
    ("blk.0.attn_q.weight", [64, 64], Q4_0),
    ("blk.0.inp_gate.weight", [64, 32], Q4_0),
    ("blk.0.proj.weight", [32, 64], Q4_0),
]
KV = (("general.architecture", "gemma4"), ("general.file_type", 2))


def nbytes(*tensors):
    total = 0
    for _, dims, tid in tensors:
        n = 1
        for d in dims:
            n *= d
        _, block, size = gguf.GGML_TYPES[tid]
        total += n // block * size
    return total


# Tied, as every Gemma E model is: the token embedding is also the output head.
TIED = [EMBED, PER_LAYER] + READ_IN_FULL
READ_PER_TOKEN = nbytes(EMBED, *READ_IN_FULL)


def write(tmp_path, tensors, name="gemma.gguf"):
    p = tmp_path / name
    p.write_bytes(build_gguf(tensors, kv=KV))
    return str(p)


def test_the_table_is_not_streamed_and_the_tied_head_still_is(tmp_path):
    s = gguf.streamed_bytes(gguf.read_tensors(write(tmp_path, TIED)))
    assert s["tied_embedding"] is True
    assert s["streamed_bytes"] == READ_PER_TOKEN
    assert s["total_bytes"] == nbytes(*TIED)
    assert s["per_layer_embedding_bytes"] == nbytes(PER_LAYER)
    assert s["head_share_pct"] == pytest.approx(100.0 * nbytes(EMBED) / READ_PER_TOKEN)


def test_with_a_separate_head_both_embedding_tables_are_left_out(tmp_path):
    s = gguf.streamed_bytes(gguf.read_tensors(write(tmp_path, TIED + [HEAD])))
    assert s["tied_embedding"] is False
    assert s["streamed_bytes"] == nbytes(HEAD, *READ_IN_FULL)


def test_a_model_without_the_table_is_counted_as_before(tmp_path):
    s = gguf.streamed_bytes(gguf.read_tensors(write(tmp_path, [EMBED] + READ_IN_FULL)))
    assert s["streamed_bytes"] == s["total_bytes"]
    assert s["per_layer_embedding_bytes"] == 0


def test_inspect_uses_the_smaller_figure_and_still_shows_the_file_size(tmp_path):
    path = write(tmp_path, TIED)
    r = cli.inspect_model(path)
    assert r["streamed_bytes"] == READ_PER_TOKEN
    assert r["total_tensor_bytes"] == nbytes(*TIED)
    assert r["file_bytes"] == (tmp_path / "gemma.gguf").stat().st_size
    text = inspection.render_text(r, __version__, peak_bw=1.0)
    assert "not read" in text and "per-layer token embedding" in text
    assert f"{1e9 / READ_PER_TOKEN:.1f} tok/s" in text

    plain = inspection.render_text(
        cli.inspect_model(write(tmp_path, [EMBED] + READ_IN_FULL, "plain.gguf")), __version__)
    assert "not read" not in plain


@pytest.fixture
def fake_bench(monkeypatch):
    """llama-bench, reporting 10 tok/s and a model size that includes the table."""
    def result(binary, path, threads, **kw):
        size = sum(t["bytes"] for _, part, _ in cli._read_local(path) for t in part)
        return {"threads": threads, "decode_ts": 10.0, "prefill_ts": 50.0,
                "model_size": size}
    monkeypatch.setattr(bench, "bench_model", result)
    monkeypatch.setattr(bench, "bench_version", lambda b: {"path": b})
    monkeypatch.setattr(bench, "find_llama_bench", lambda *a: "llama-bench")


def measure(tmp_path, command, path, *extra):
    """The one model's entry from the JSON that ``run`` or ``diagnose`` writes."""
    out = tmp_path / f"out-{command}{len(extra)}"
    models = ["--models", path] if command == "run" else [path]
    assert cli.main([command, *models, "--threads", "1", "--peak-bw", "10", "--quiet",
                     "--out", str(out), *extra]) == 0
    name = "roofline.json" if command == "run" else "diagnosis.json"
    (model,) = json.loads((out / name).read_text(encoding="utf-8"))["analysis"]["models"]
    return model


def test_every_measuring_command_agrees_with_inspect(tmp_path, fake_bench):
    path = write(tmp_path, TIED)
    for command, extra in (("diagnose", ()), ("diagnose", ("--file-bytes",)), ("run", ())):
        model = measure(tmp_path, command, path, *extra)
        # Tied, so there is no other lookup table and both conventions give one number.
        assert model["bytes_per_token"] == READ_PER_TOKEN, (command, extra)
        assert model["model_size"] == nbytes(*TIED)
        assert model["file_bytes"] > model["model_size"]


def test_advise_measure_uses_the_same_bytes(tmp_path, fake_bench):
    paths = [write(tmp_path, TIED, "a.gguf"), write(tmp_path, TIED, "b.gguf")]
    out = tmp_path / "advise.json"
    assert cli.main(["advise", "--measure", "--models", *paths, "--threads-sweep", "1",
                     "--json", str(out)]) == 0
    rows = json.loads(out.read_text(encoding="utf-8"))["measured"]
    assert [r["streamed_GBs"] for r in rows] == pytest.approx(
        [10.0 * READ_PER_TOKEN / 1e9] * 2)


def test_run_still_counts_the_whole_model_when_there_is_no_table(tmp_path, fake_bench):
    tensors = [EMBED, HEAD] + READ_IN_FULL
    model = measure(tmp_path, "run", write(tmp_path, tensors))
    assert model["bytes_per_token"] == nbytes(*tensors)
    assert model["bytes_source"] == "llama-bench model_size"


def test_a_split_model_has_the_table_taken_off_in_whichever_part_holds_it(
        tmp_path, fake_bench):
    first = write(tmp_path, [EMBED] + READ_IN_FULL, "m-00001-of-00002.gguf")
    write(tmp_path, [PER_LAYER], "m-00002-of-00002.gguf")
    assert measure(tmp_path, "diagnose", first)["bytes_per_token"] == READ_PER_TOKEN
    assert cli.inspect_model(first)["streamed_bytes"] == READ_PER_TOKEN


def test_the_reports_say_the_table_was_left_out():
    streamed = {"total_bytes": 2_800_000_000, "streamed_bytes": 1_500_000_000,
                "per_layer_embedding_bytes": 1_300_000_000, "tied_embedding": True,
                "head_share_pct": 28.0}
    note = report._streamed_note({"streamed": streamed})
    assert "the per-layer token embedding is a row lookup" in note
    resident = {"analysis": {"models": [
        {"bytes_source": "llama-bench model_size less the per-layer token embedding"}]}}
    assert "looks up one row of it per token" in " ".join(report._caveats(resident))
    plain = {"analysis": {"models": [{"bytes_source": "llama-bench model_size"}]}}
    assert report._caveats(plain) == report.STANDING_CAVEATS
