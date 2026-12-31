"""Tensors that are in the file and that ordinary decode does not read.

Besides the embedding tables tested in test_per_layer_embedding.py: learned position
embeddings, which are row lookups, and multi-token-prediction (NextN) layers, which
llama.cpp does not load unless asked to.
"""

import pytest
from test_inspect_remote import build_gguf
from test_per_layer_embedding import (  # noqa: F401 (fake_bench is a fixture)
    fake_bench,
    measure,
    nbytes,
    write,
)

from llama_roofline import __version__, cli, gguf, inspection, report

F32, Q4_0, Q8_0 = 0, 2, 8

EMBED = ("token_embd.weight", [64, 512], Q8_0)
HEAD = ("output.weight", [64, 512], Q8_0)
POSITION = ("position_embd.weight", [64, 1024], F32)
TRUNK = [("blk.0.attn_q.weight", [64, 64], Q4_0), ("blk.1.attn_q.weight", [64, 64], Q4_0)]
# The extra block holds ordinary tensors as well as the ones named nextn.
NEXTN = [("blk.2.attn_q.weight", [64, 256], Q4_0), ("blk.2.nextn.eh_proj.weight", [128, 64], Q8_0),
         ("blk.2.nextn.embed_tokens.weight", [64, 512], Q8_0)]


def stream(tmp_path, tensors):
    return gguf.streamed_bytes(gguf.read_tensors(write(tmp_path, tensors)))


@pytest.mark.parametrize("head", [[], [HEAD]], ids=["tied", "separate-head"])
def test_a_position_table_is_a_row_lookup(tmp_path, head):
    s = stream(tmp_path, [EMBED, POSITION] + TRUNK + head)
    assert s["streamed_bytes"] == nbytes(*(head or [EMBED]), *TRUNK)
    assert s["position_embedding_bytes"] == nbytes(POSITION)


def test_prediction_layers_are_not_read_and_the_ordinary_ones_are(tmp_path):
    s = stream(tmp_path, [EMBED, HEAD] + TRUNK + NEXTN)
    assert s["streamed_bytes"] == nbytes(HEAD, *TRUNK)
    assert s["nextn_bytes"] == nbytes(*NEXTN)
    assert s["total_bytes"] == nbytes(EMBED, HEAD, *TRUNK, *NEXTN)


def test_block_numbers_are_compared_whole(tmp_path):
    # blk.1 is an ordinary layer although "blk.1" also begins "blk.10", which is not.
    tensors = [EMBED, HEAD] + TRUNK + [("blk.10.nextn.eh_proj.weight", [128, 64], Q8_0)]
    assert stream(tmp_path, tensors)["streamed_bytes"] == nbytes(HEAD, *TRUNK)


def test_a_file_of_prediction_layers_only_reads_all_of_them(tmp_path):
    # An "mtp-" draft model has no ordinary layers: what it holds is what it runs.
    s = stream(tmp_path, [EMBED] + NEXTN)
    assert s["nextn_bytes"] == 0
    assert s["streamed_bytes"] == nbytes(EMBED, *NEXTN)


def test_inspect_says_what_was_left_out_and_why(tmp_path):
    r = cli.inspect_model(write(tmp_path, [EMBED, POSITION] + TRUNK + NEXTN))
    assert r["nextn_bytes"] == nbytes(*NEXTN)
    assert r["position_embedding_bytes"] == nbytes(POSITION)
    assert r["total_tensor_bytes"] == nbytes(EMBED, POSITION, *TRUNK, *NEXTN)
    text = " ".join(inspection.render_text(r, __version__).split())
    assert "MB of position embedding" in text
    assert "layers, which current llama.cpp does not load by default" in text


def test_run_leaves_out_layers_that_were_not_loaded(tmp_path, fake_bench):  # noqa: F811
    model = [EMBED, HEAD] + TRUNK
    path = write(tmp_path, model + NEXTN)
    entry = measure(tmp_path, "run", path)
    # `run` keeps the embedding table in: that is its convention for every model.
    assert entry["bytes_per_token"] == nbytes(*model)
    assert entry["bytes_source"].endswith("less the multi-token-prediction layers")
    assert measure(tmp_path, "diagnose", path)["bytes_per_token"] == nbytes(HEAD, *TRUNK)


def test_the_diagnosis_explains_the_gap():
    base = {"total_bytes": 1000, "streamed_bytes": 700, "head_share_pct": 10.0}
    note = report._streamed_note({"streamed": dict(base, tied_embedding=True, nextn_bytes=300)})
    assert "the multi-token-prediction layers are not loaded by default" in note
    assert "row lookup" not in note
    note = report._streamed_note({"streamed": dict(
        base, tied_embedding=False, position_embedding_bytes=100)})
    assert "the token and position embeddings are row lookups" in note
    caveats = report._caveats({"analysis": {"models": [
        {"bytes_source": "file size less the multi-token-prediction layers"}]}})
    assert "does not load them by default" in " ".join(caveats)


@pytest.mark.parametrize("tid,known", [(43, True), (99, False)], ids=["F8_E4M3", "unknown"])
def test_diagnose_and_run_size_every_tensor_inspect_can(tmp_path, tid, known, fake_bench):  # noqa: F811
    # Qwen3.8 Flash Next can carry its per-layer table as F8_E4M3 (type 43). Type 99 does
    # not exist, and is sized from the offsets of its neighbours.
    table = ("per_layer_token_embd.weight", [256, 512], tid)
    size = 256 * 512
    tensors = [EMBED, table, HEAD] + TRUNK
    path = tmp_path / "m.gguf"
    path.write_bytes(build_gguf(tensors, sizes=[None, size] + [None] * 3))
    assert (gguf.read_tensors(str(path))[1]["bytes"] == size) is known
    entry = cli.new_model_entry(str(path))
    shown = cli.inspect_model(str(path))
    assert entry["per_layer_embedding_bytes"] == size == shown["per_layer_embedding_bytes"]
    assert entry["streamed"]["streamed_bytes"] == shown["streamed_bytes"]
    assert measure(tmp_path, "diagnose", str(path))["bytes_per_token"] == nbytes(HEAD, *TRUNK)
    assert measure(tmp_path, "run", str(path))["bytes_per_token"] == nbytes(EMBED, HEAD, *TRUNK)


def test_the_newest_type_ids_have_the_sizes_ggml_gives_them(tmp_path):
    # ggml.c at 6ea86e8: sizeof(ggml_fp8_e4m3_t) is 1; block_ptq1_0 is 24 + 2 + 2 bytes.
    path = write(tmp_path, [("a", [256], 43), ("b", [256], 143)])
    assert [(t["type"], t["bytes"]) for t in gguf.read_tensors(path)] == [
        ("F8_E4M3", 256), ("PTQ1_0", 56)]
