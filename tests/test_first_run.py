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
