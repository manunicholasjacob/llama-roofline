"""Results saved by 0.2.4 and earlier, rendered by a version that counts bytes differently.

tests/data holds what the 0.2.4 release wrote for `diagnose` and for `run`, on a small
synthetic file with the tensor names of a Gemma 4 E model and an ordinary one beside it.
llama-bench was replaced by fixed numbers. 0.2.4 put the Gemma file at 90% of the ceiling;
without its per-layer table it is at 45%.
"""

import json
import os
import shutil

import pytest
from test_first_run import fake_bench  # noqa: F401 (a fixture)
from test_first_run import write_model

from llama_roofline import cli, report

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SAVED = ["diagnosis-0.2.4.json", "roofline-0.2.4.json"]


@pytest.fixture(params=SAVED)
def saved(request, tmp_path):
    return shutil.copy(os.path.join(DATA, request.param), tmp_path / "results.json")


def text_of(capsys):
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("flags", [[], ["--reanalyze"]], ids=["report", "reanalyze"])
def test_an_old_result_keeps_its_caveat_and_asks_for_a_new_measurement(saved, flags, capsys):
    for _ in range(2):  # the second time, --reanalyze has already replaced the version stamp
        assert cli.main(["report", str(saved)] + flags) == 0
        out = text_of(capsys)
        assert "measured with llama-roofline 0.2.4" in out
        assert "of gemma-e (gemma4) may be too high" in out
        # Not true of these figures, whatever version prints them.
        assert "per-layer token embedding" not in out
        assert "are excluded too" not in out


def test_reanalyze_records_what_measured_the_bytes(saved):
    assert cli.main(["report", str(saved), "--reanalyze"]) == 0
    assert cli.main(["report", str(saved), "--reanalyze"]) == 0
    with open(saved, encoding="utf-8") as f:
        after = json.load(f)
    assert after["measured_with"] == "0.2.4"
    assert "bytes_accounting" not in after


def test_the_markdown_report_and_the_terminal_both_warn(saved, tmp_path, capsys):
    md = tmp_path / "r.md"
    assert cli.main(["report", str(saved), "--markdown", str(md)]) == 0
    assert "measure again" in md.read_text(encoding="utf-8")
    assert "measure again" in capsys.readouterr().err


@pytest.mark.parametrize("arch,diagnosed,ran", [
    ("gemma3n", True, True), ("glm4moe", True, True),
    ("gpt2", True, False),  # `run` counts the position table, then and now
    ("llama", False, False), (None, False, False)])
def test_only_models_that_can_be_affected_are_named(arch, diagnosed, ran):
    for name, expected in zip(SAVED, (diagnosed, ran)):
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            results = json.load(f)
        for m in results["analysis"]["models"]:
            m["arch"] = arch
        assert bool(report.measure_again(results)) is expected


@pytest.mark.parametrize("command,name", [("diagnose", "diagnosis.json"),
                                          ("run", "roofline.json")])
def test_a_new_result_does_not_ask_for_another(tmp_path, fake_bench, capsys,  # noqa: F811
                                               command, name):
    model = str(write_model(tmp_path / "a.gguf"))
    args = [model] if command == "diagnose" else ["--models", model, "--no-plot"]
    assert cli.main([command] + args + ["--threads", "1", "--peak-bw", "10",
                                        "--out", str(tmp_path)]) == 0
    with open(tmp_path / name, encoding="utf-8") as f:
        results = json.load(f)
    results["analysis"]["models"][0]["arch"] = "gemma4"
    (tmp_path / name).write_text(json.dumps(results))
    capsys.readouterr()
    assert cli.main(["report", str(tmp_path / name), "--reanalyze"]) == 0
    out = text_of(capsys)
    assert "measure again" not in out
    assert ("position embedding and multi-token-prediction layers are excluded too"
            in out) is (command == "diagnose")
