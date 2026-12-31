"""What someone meets the first time they run ``diagnose``, in a directory of their own."""

import os

import pytest
from test_inspect_remote import build_gguf

from llama_roofline import bench, cli, roofline

Q8_0 = 8


def write_model(path, rows=128):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_gguf([("blk.0.attn_q.weight", [64, rows], Q8_0),
                                 ("output.weight", [64, 128], Q8_0)]))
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
                "XDG_CACHE_HOME"):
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
    assert cli.hf_hub_cache() == os.path.join(str(home / "hf"), "hub")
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


def test_projectors_and_draft_models_are_not_picked(home):
    hub = home / ".cache" / "huggingface" / "hub"
    for name in ("m-Q4_0.gguf", "mmproj-m-Q8_0.gguf", "mtp-m-Q8_0.gguf", "eagle3-m.gguf"):
        hub_file(hub, "org/repo", name)
    write_model(home / "models" / "x.mmproj-f16.gguf")
    assert [os.path.basename(p) for p in cli.find_models()] == ["m-Q4_0.gguf"]


def test_a_model_larger_than_memory_is_not_picked(home, fake_bench, monkeypatch, capsys):
    hub = home / ".cache" / "huggingface" / "hub"
    hub_file(hub, "org/repo", "small.gguf")
    big = hub_file(hub, "org/repo", "big.gguf")
    with open(big, "ab") as f:
        f.truncate(3_000_000)
    monkeypatch.setattr(cli.sysinfo, "total_ram_bytes", lambda: 2_000_000)
    assert cli.main(["diagnose", "--threads", "1", "--peak-bw", "10"]) == 0
    out = capsys.readouterr().out
    assert "leaving out 1 model(s) larger" in out
    assert "found 2 model(s), using 1: small.gguf" in out
    # Named on the command line, or with nothing smaller to use, it is measured.
    assert cli.that_fit_in_memory([str(big)], 2_000_000) == [str(big)]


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
