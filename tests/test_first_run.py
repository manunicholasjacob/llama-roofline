"""What someone meets the first time they run ``diagnose``, in a directory of their own."""

import json
import os

import pytest
from test_inspect_remote import build_gguf

from llama_roofline import bench, cli, roofline

Q8_0 = 8


def write_model(path, rows=128, kv=(("general.architecture", "llama"),)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_gguf([("blk.0.attn_q.weight", [64, rows], Q8_0),
                                 ("output.weight", [64, 128], Q8_0)], kv=kv))
    return path


def link(make, src, dst):
    """Create a link, or skip where the platform or the account does not allow it."""
    try:
        make(src, dst)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a link here: {exc}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home directory that is also the current one, with nothing else searched."""
    for var in ("LLAMA_MODELS", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME",
                "XDG_CACHE_HOME", "LLAMA_CACHE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "MODEL_DIRS", [d for d in cli.MODEL_DIRS
                                            if d == "models" or d.startswith("~")])
    return tmp_path


# ---------------------------------------------------------------- each file once

def test_a_model_under_two_searched_places_is_found_once(home):
    # The current directory, ./models and ~/models all reach this file.
    model = write_model(home / "models" / "a.gguf")
    found = cli.find_models()
    assert len(found) == 1 and os.path.samefile(found[0], model)


@pytest.mark.parametrize("make", [os.symlink, os.link], ids=["symlink", "hardlink"])
def test_a_link_to_a_model_is_not_a_second_model(home, make):
    model = write_model(home / "models" / "a.gguf")
    link(make, model, home / "models" / "b.gguf")
    assert len(cli.find_models()) == 1
    assert len(cli.expand_model_args([str(home / "models")])) == 1


def test_a_linked_directory_is_not_a_second_set_of_models(home):
    write_model(home / "models" / "a.gguf")
    link(lambda s, d: os.symlink(s, d, target_is_directory=True),
         home / "models", home / "Documents")
    assert len(cli.find_models([str(home / "models"), str(home / "Documents")],
                               defaults=False)) == 1


def test_two_files_with_the_same_content_are_two_files(home):
    write_model(home / "models" / "a.gguf")
    write_model(home / "models" / "b.gguf")
    assert len(cli.find_models()) == 2


def test_a_dangling_link_is_not_a_model(home):
    link(os.symlink, home / "gone.gguf", home / "a.gguf")
    assert cli.find_models() == []


# ---------------------------------------------------------------- fits need two sizes

def measured(name, nbytes, speed):
    return {"name": name, "bytes_per_token": nbytes,
            "runs": [{"threads": 2, "decode_ts": speed, "prefill_ts": 60.0}]}


def test_no_fit_across_models_of_one_size():
    a = roofline.analyze([measured("a", 400_000_000, 29.0),
                          measured("a", 400_000_000, 26.8)], 25.0)
    assert a["fit"] is None
    assert any("slope cannot be fitted" in w for w in a["warnings"])


def test_two_sizes_are_still_fitted():
    a = roofline.analyze([measured("a", 400_000_000, 30.0),
                          measured("b", 800_000_000, 15.0)], 25.0)
    assert a["fit"]["n_points"] == 2 and a["fit"]["r2"] == pytest.approx(1.0)


# ---------------------------------------------------------------- the whole command

@pytest.fixture
def fake_bench(monkeypatch):
    def result(binary, path, threads, **kw):
        return {"threads": threads, "decode_ts": 10.0, "prefill_ts": 50.0}
    monkeypatch.setattr(bench, "bench_model", result)
    monkeypatch.setattr(bench, "bench_version", lambda b: {"path": b})
    monkeypatch.setattr(bench, "find_llama_bench", lambda *a: "llama-bench")


def test_diagnose_next_to_a_models_directory_measures_the_model_once(
        home, fake_bench, capsys):
    write_model(home / "models" / "a.gguf")
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "10"]) == 0
    out = capsys.readouterr().out
    assert "found 1 model(s), using 1: a.gguf" in out
    assert "THE ROOFLINE" not in out


# ---------------------------------------------------------------- the hub cache

def hub_file(hub, repo, name, revision="rev1", blob=None, main=True):
    """One file as huggingface_hub stores it: a blob, and a snapshot link to the blob."""
    root = hub / ("models--" + repo.replace("/", "--"))
    target = write_model(root / "blobs" / (blob or f"hash-of-{name}-{revision}"))
    if main:
        (root / "refs").mkdir(exist_ok=True)
        (root / "refs" / "main").write_text(revision)
    path = root / "snapshots" / revision / name
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.symlink_to(os.path.relpath(target, path.parent))
    except OSError:  # Windows without the privilege: the hub library moves the blob here
        target.rename(path)
    return path


@pytest.mark.parametrize("var,below", [
    (None, ".cache/huggingface/hub"), ("XDG_CACHE_HOME", "huggingface/hub"),
    ("HF_HOME", "hub"), ("HUGGINGFACE_HUB_CACHE", "."), ("HF_HUB_CACHE", ".")])
def test_the_hub_cache_is_searched_where_the_environment_puts_it(
        home, monkeypatch, var, below):
    base = home if var is None else home / "elsewhere" / "deep" / "down"
    if var:
        monkeypatch.setenv(var, str(base))
    model = hub_file(base / below, "org/repo", "a-Q8_0.gguf")
    assert [os.path.normpath(p) for p in cli.find_models()] == [str(model)]


def test_the_more_specific_cache_variable_wins(home, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "xdg"))
    monkeypatch.setenv("HF_HOME", str(home / "hf"))
    assert cli.hub_caches() == [os.path.join(str(home / "hf"), "hub")]
    monkeypatch.setenv("HF_HUB_CACHE", "~/hub")
    assert os.path.normpath(cli.hf_hub_cache()) == str(home / "hub")


def test_the_current_revision_of_a_hub_file_is_used_once(home):
    hub = home / ".cache" / "huggingface" / "hub"
    hub_file(hub, "org/repo", "a.gguf", "old", main=False)
    new = hub_file(hub, "org/repo", "a.gguf", "new")
    hub_file(hub, "org/repo", "a.gguf", "later", main=False)
    hub_file(hub, "org/repo", "only-in-old.gguf", "old", main=False)
    found = cli.find_models()
    assert str(new) in [os.path.normpath(p) for p in found]
    assert sorted(os.path.basename(p) for p in found) == ["a.gguf", "only-in-old.gguf"]


def test_a_hub_model_linked_from_the_models_directory_is_found_once(home):
    path = hub_file(home / ".cache" / "huggingface" / "hub", "org/repo", "a.gguf")
    (home / "models").mkdir()
    link(os.link, os.path.realpath(path), home / "models" / "mine.gguf")
    assert [os.path.basename(p) for p in cli.find_models()] == ["mine.gguf"]


def test_a_split_hub_model_needs_all_its_parts(home):
    hub = home / ".cache" / "huggingface" / "hub"
    for i in (1, 2):
        hub_file(hub, "org/whole", f"Q4/m-{i:05d}-of-00002.gguf")
    hub_file(hub, "org/partial", "n-00001-of-00002.gguf")
    assert [os.path.basename(p) for p in cli.find_models()] == ["m-00001-of-00002.gguf"]


@pytest.mark.parametrize("kv", [(), (("general.architecture", "llama"),)],
                         ids=["no-header", "llama"])
@pytest.mark.parametrize("name,kind", [
    ("m-Q4_0.gguf", None), ("mmproj-m-Q8_0.gguf", "projector"),
    ("x.mmproj-f16.gguf", "projector"), ("mtp-m-Q8_0.gguf", "draft model"),
    ("eagle3-m.gguf", "draft model")])
def test_files_that_come_with_a_model_are_told_by_name(tmp_path, name, kind, kv):
    assert cli.not_a_text_model(str(write_model(tmp_path / name, kv=kv))) == kind


@pytest.mark.parametrize("arch,type_,kind", [
    ("llama", "model", None), ("gemma4", None, None), ("clip", "mmproj", "projector"),
    ("clip", None, "projector"), ("nomic-bert", "model", "encoder"),
    ("flux", None, "image model"), ("dflash", "model", "draft model"),
    ("llama", "adapter", "adapter"), (None, "imatrix", "importance matrix")])
def test_files_that_are_not_text_models_are_told_by_their_header(tmp_path, arch, type_, kind):
    kv = [("general.architecture", arch)] * bool(arch) + [("general.type", type_)] * bool(type_)
    path = write_model(tmp_path / "a.gguf", kv=kv + [("tokenizer.ggml.model", "gpt2")])
    assert cli.not_a_text_model(str(path)) == kind


def test_imatrix_in_a_name_is_only_a_matrix_without_a_model(tmp_path):
    # "imatrix" is also how people label a model that was quantized with one.
    assert cli.not_a_text_model(str(write_model(tmp_path / "m-imatrix-Q4_K_M.gguf"))) is None
    matrix = write_model(tmp_path / "imatrix.gguf", kv=())
    assert cli.not_a_text_model(str(matrix)) == "importance matrix"


def test_what_is_left_out_is_counted(home, fake_bench, capsys):
    hub = home / ".cache" / "huggingface" / "hub"
    hub_file(hub, "org/repo", "m-Q4_0.gguf")
    hub_file(hub, "org/repo", "mmproj-m-f16.gguf")
    write_model(home / "models" / "embed.gguf", kv=(("general.architecture", "bert"),))
    write_model(home / "models" / "embed2.gguf", rows=256,
                kv=(("general.architecture", "bert"),))
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "10"]) == 0
    out = capsys.readouterr().out
    assert "leaving out 3 file(s) that are not text models (2 encoder, 1 projector)" in out
    assert "found 1 model(s), using 1: m-Q4_0.gguf" in out


def test_only_other_files_is_not_reported_as_an_empty_disk(home, capsys):
    write_model(home / "models" / "embed.gguf", kv=(("general.architecture", "bert"),))
    assert cli.main(["diagnose"]) == 2
    assert "found 1 GGUF file(s), but no text model (1 encoder)" in capsys.readouterr().err


def test_llama_cache_is_searched_as_a_hub_cache_and_as_a_plain_directory(home, monkeypatch):
    cache = home / "elsewhere" / "deep" / "down"
    monkeypatch.setenv("LLAMA_CACHE", str(cache))
    hub_file(cache, "org/repo", "a.gguf")
    write_model(cache / "org_repo_b.gguf")  # how llama.cpp stored downloads before
    hub_file(home / ".cache" / "huggingface" / "hub", "org/other", "c.gguf")
    assert [os.path.basename(p) for p in cli.find_models()] == [
        "org_repo_b.gguf", "a.gguf", "c.gguf"]


def test_a_revision_that_disappears_during_the_search_is_no_error(home, monkeypatch):
    hub_file(home / ".cache" / "huggingface" / "hub", "org/repo", "a.gguf")

    def gone(path):
        raise FileNotFoundError(path)
    monkeypatch.setattr(os.path, "getmtime", gone)
    assert len(cli.find_models()) == 1


@pytest.mark.parametrize("name", ["short.gguf", "m-00001-of-00002.gguf"])
def test_a_link_to_part_one_does_not_hide_the_split_model(home, name):
    parts = [write_model(home / "store" / "x" / f"m-{i:05d}-of-00002.gguf") for i in (1, 2)]
    (home / "models").mkdir()
    link(os.symlink, parts[0], home / "models" / name)
    # llama.cpp cannot open the model through the link: part 2 is not beside it.
    assert cli.find_models([str(home / "models")], defaults=False) == [str(parts[0])]
    assert cli.expand_model_args([str(home / "models" / name)]) == [str(parts[0])]


def test_two_files_that_share_an_inode_number_are_told_apart_by_size(home, monkeypatch):
    write_model(home / "models" / "a.gguf")
    write_model(home / "models" / "b.gguf", rows=256)
    real = os.stat

    def one_number(path, *a, **kw):
        st = real(path, *a, **kw)
        return os.stat_result(st[:1] + (7,) + st[2:]) if str(path).endswith(".gguf") else st
    monkeypatch.setattr(os, "stat", one_number)
    keys = {cli.file_identity(str(home / "models" / n)) for n in ("a.gguf", "b.gguf")}
    assert len(keys) == 2


def test_a_model_larger_than_memory_is_not_picked(home, fake_bench, monkeypatch, capsys):
    hub = home / ".cache" / "huggingface" / "hub"
    hub_file(hub, "org/repo", "small.gguf")
    big = hub_file(hub, "org/repo", "big.gguf")
    with open(big, "ab") as f:
        f.truncate(3_000_000)
    monkeypatch.setattr(cli.sysinfo, "total_ram_bytes", lambda: 2_000_000)
    options = ["--threads", "1", "--peak-bw", "10"]
    assert cli.main(["diagnose"] + options) == 0
    out = capsys.readouterr().out
    assert "leaving out 1 model(s) larger than this machine's memory (0.0 GB)" in out
    assert "found 2 model(s), using 1: small.gguf" in out
    # Named on the command line, it is measured all the same.
    assert cli.main(["diagnose", str(big)] + options) == 0
    out = capsys.readouterr().out
    assert "leaving out" not in out and "\n  big  (3 MB" in out
    with open(home / "llama-roofline-out" / "diagnosis.json", encoding="utf-8") as f:
        (model,) = json.load(f)["analysis"]["models"]
    assert model["name"] == "big" and model["ok"]


def test_when_every_model_is_larger_than_memory_it_says_so(home, fake_bench, monkeypatch,
                                                           capsys):
    write_model(home / "models" / "a.gguf")
    monkeypatch.setattr(cli.sysinfo, "total_ram_bytes", lambda: 1000)
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "10"]) == 0
    out = capsys.readouterr().out
    assert "every model found is larger than this machine's memory" in out
    assert "using 1: a.gguf" in out


def test_an_empty_search_names_the_hub_cache(home, monkeypatch, capsys):
    monkeypatch.setenv("HF_HOME", str(home / "hf"))
    assert cli.main(["diagnose"]) == 2
    assert os.path.join(str(home / "hf"), "hub") in capsys.readouterr().err


# ---------------------------------------------------------------- the README's first steps

def test_the_readme_starts_with_an_install_that_works_on_a_managed_python():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        text = f.read()
    first = text.index("install llama-roofline")
    assert text[:first].endswith("pipx ")
    assert "-m venv" in text[first:first + 700]
    assert "externally-managed-environment" in text[first:first + 700]
    # Neither is there on a fresh Debian or Ubuntu.
    assert "sudo apt install pipx" in text[first:first + 700]
    assert text.index("sudo apt install python3-venv") < text.index("-m venv")


def test_no_report_says_that_the_whole_model_is_read(home, fake_bench, capsys):
    write_model(home / "models" / "a.gguf", rows=100_000)
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "0.08"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "Yes. Decode is memory-bandwidth-bound" in out
    assert "Every token reads the weights it uses out of RAM again" in out


# ---------------------------------------------------------------- nothing measured

@pytest.fixture
def broken_bench(monkeypatch, fake_bench):
    def fail(*a, **kw):
        raise bench.BenchError("llama-bench exited 127:\nlibllama.so: cannot open")
    monkeypatch.setattr(bench, "bench_model", fail)


def test_a_diagnosis_where_everything_failed_is_not_offered_for_sharing(
        home, broken_bench, capsys):
    write_model(home / "models" / "a.gguf")
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "10"]) == 1
    captured = capsys.readouterr()
    assert "shareable" not in captured.out
    assert "no result to share" in captured.out
    assert "every benchmark failed" in captured.err
    saved = (home / "llama-roofline-out" / "diagnosis.md").read_text(encoding="utf-8")
    assert "- a: llama-bench exited 127: libllama.so: cannot open" in saved
    assert "## The answer" not in saved


def test_one_success_is_still_a_result_to_share(home, fake_bench, monkeypatch, capsys):
    write_model(home / "models" / "a.gguf")
    write_model(home / "models" / "b.gguf", rows=256)
    works = bench.bench_model

    def half(binary, path, threads, **kw):
        if path.endswith("b.gguf"):
            raise bench.BenchError("out of memory")
        return works(binary, path, threads, **kw)
    monkeypatch.setattr(bench, "bench_model", half)
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "10"]) == 0
    assert "shareable" in capsys.readouterr().out
