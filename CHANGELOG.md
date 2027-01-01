# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.6] - 2027-01-01

**If you used this tool on a mixture-of-experts (MoE) model, its figures were wrong.** Every
version up to 0.2.5 counted all the experts as read for every token. A token uses only a few
of them. Bytes per token were 3.6 to 18.2 times too high in the 22 public files counted for this
fix. Examples are Qwen3 30B A3B, gpt-oss, Mixtral, Gemma 4 26B A4B, GLM 4.5 Air and DeepSeek.
Dense models are not affected, and their figures have not changed.

| command | versions | what was wrong for a MoE model |
|---|---|---|
| `inspect` | 0.2.0 to 0.2.5 | the per-token figure, and the share of the output head in it |
| `inspect --peak-bw` and the browser inspector | 0.2.3 to 0.2.5 | the same, and the ceiling. It was called an upper bound on decode and was several times too low |
| `diagnose` | 0.2.0 to 0.2.5 | the verdict, the GB/s, the percentage and the ceiling. It could answer "Yes. Decode is memory-bandwidth-bound" when it was not |
| `run` | 0.1.0 to 0.2.5 | the GB/s, the percentage, the size comparison with other models, and the fit if every model was a MoE model. Its verdict never used MoE models |
| `advise --measure` | 0.2.0 to 0.2.5 | the MiB per token and the GB/s |

Measure such a model again. `report` now says so for results saved by an older version, which
cannot be corrected because the file does not list the tensors.

### Changed
- `streamed_bytes`, in the JSON of `inspect` and `diagnose` and from `gguf.streamed_bytes()`,
  counts only the routed share of the experts. It is null where that is not known.
  `gguf.streamed_bytes()` takes the metadata as a second argument and needs it for a MoE
  model. `bytes_per_token` follows it, and `run` takes the unused experts off the model size.
- The JSON for a MoE model has a new `experts` object: how many experts there are, how many a
  token uses, their bytes, the part of them that is read, and the old figure as
  `bytes_per_token_all_experts`. The JSON for other models has no new key.
- No fit is made from MoE models. They were always left out next to a dense model, but a run
  with nothing else was fitted, under a warning that said it was not.

### Fixed
- Bytes per token for MoE models. The expert tensors (`ffn_gate_exps`, `ffn_up_exps`,
  `ffn_down_exps` and the merged `ffn_gate_up_exps`) are counted at the share the header
  gives, `expert_used_count` of `expert_count`, layer by layer if the layers differ. Shared
  experts and the router are still read in full, and prediction layers are still left out
  once. Files with one tensor per expert, like the first Mixtral ones, are handled as well.

  MB per token, and the ceiling in tokens per second at 14 GB/s:

  | file | experts used | 0.2.5 | now | ceiling 0.2.5 | ceiling now |
  |---|---:|---:|---:|---:|---:|
  | Qwen4 35B A3B chimachima-kaiPTQ Q2_K_S (kaitchup) | 8 of 256 | 11911.3 | about 2527.0 | 1.18 | about 5.5 |
  | Qwen3 30B A3B Q4_K_M (unsloth) | 8 of 128 | 18375.7 | 1919.6 | 0.76 | 7.3 |
  | gpt-oss 20B MXFP4 (ggml-org) | 4 of 32 | 11481.2 | 2574.7 | 1.22 | 5.4 |
  | Mixtral 8x7B Q4_K_M (TheBloke) | 2 of 8 | 26367.0 | 7341.7 | 0.53 | 1.9 |
  | Gemma 4 26B A4B Q4_0 (ggml-org) | 8 of 128 | 14602.3 | 2558.8 | 0.96 | 5.5 |
  | GLM 4.5 Air Q2_K (unsloth) | 8 of 128 | 43642.0 | 5686.8 | 0.32 | 2.5 |
  | DeepSeek V3.2 Q4_K_M (unsloth) | 8 of 256 | 404871.4 | 23199.9 | 0.03 | 0.6 |
  | OLMoE 1B 7B Q4_K_M (allenai) | 8 of 64 | 4153.8 | 740.7 | 3.37 | 18.9 |
  | Qwen3.8 Flash Next Q8_0 (unsloth) | 10 of 512 | 133138.3 | 7299.4 | 0.11 | 1.9 |
  | Nemotron 3 Puzzle 75B A9B Q4_K_M (YanissAmz) | 4 to 18 of 512 | 48923.2 | 5645.4 | 0.29 | 2.5 |

  All the files, with repositories, revisions and exact byte counts, are in
  [docs/moe-bytes-per-token.csv](docs/moe-bytes-per-token.csv). The MoE rows in the table of
  0.2.5 below and in `docs/bytes-per-token-0.2.5.csv` count every expert and are too high.

  The new figures were tested by running six MoE files from three families and three dense
  ones. A decoded token touches the counted bytes of the file to within 0.8%, and no MoE model
  went above its ceiling: in `diagnose` they reached 51 to 88% of it. With the old count the
  same command gave 152 to 440%. The table and its limits are in
  [docs/METHOD.md](docs/METHOD.md#4-bytes-per-token).
- When the header does not say how many experts a token uses, or the number does not fit the
  tensors, or the experts are stored in a way this version does not know (GroveMoE is one),
  there is no per-token figure, no ceiling and no verdict for that model, and one line says
  why. That includes a file with expert tensors and no `expert_count`, which was treated as
  dense.
- Files whose experts are packed to different sizes, such as the chimachima-kaiPTQ ones above,
  get the average over the experts. It is marked as an estimate and not called an upper bound.
- The caveat about long contexts was backwards, in the reports, the README and the guide.
  It said that bytes per token is an overestimate once the KV cache grows large. The cache
  is read on every token and is not counted, so the figure is an underestimate, and a ceiling
  in tokens per second is too high. No number changes.
- `report --plot` on results with nothing to draw says so instead of ending in a traceback.

## [0.2.5] - 2026-12-31

**If you measured Gemma 3n, a Gemma 4 E model or another model with a per-layer token
embedding, measure it again.** Bytes per token was 1.4 to 2.1 times too high for the ten such
files checked. The GB/s and the percentage of the memory ceiling were too high by the same
factor, so "decode is memory-bandwidth-bound" may have been the wrong answer, and the ceiling
in tokens per second was too low. A roofline fitted across several models is skewed if one of
them was such a model. In the other files that were wrong, the error was up to 9% (GPT-2 and
StarCoder) and up to 3.4% (models with multi-token-prediction layers).

Affected: `run` in every version up to 0.2.4; `inspect`, `diagnose` and `advise --measure`
from 0.2.0 to 0.2.4; and the browser inspector until this release. `run` never took the
position table of GPT-2 and StarCoder off, and still does not. A saved results file cannot be
corrected, because it does not list the tensors. `report` now names the models to measure
again, where the file recorded their architecture.

### Added
- `diagnose` with no arguments also searches the Hugging Face hub cache, where
  `llama-cli -hf`, `llama-server -hf` and `hf download` now put their files. `LLAMA_CACHE`,
  `HF_HUB_CACHE`, `HF_HOME` and `XDG_CACHE_HOME` are respected. Each model is listed once by
  its readable name, not again as a blob or as an older revision.
- When it searches by itself, `diagnose` leaves out GGUF files that are not text models:
  projectors, draft models, encoders, image and speech models, adapters and importance
  matrices. It goes by the architecture in the header and by the names llama.cpp gives the
  files it downloads beside a model, and prints how many it left out.
- When it searches by itself, `diagnose` leaves out models larger than the machine's memory,
  in whichever directory they are, and prints how many. If every model is larger it uses them
  and says so. A file named on the command line is measured whatever it is.
- Results files record how bytes were counted (`bytes_accounting`). `report` on a file from
  0.2.4 or earlier prints the caveat that was true of it, and names the models to measure
  again. `report --reanalyze` keeps the version that made the measurement as `measured_with`.
- Names and exact sizes for the ggml tensor types `F8_E4M3` and `PTQ1_0`.

### Changed
- `streamed_bytes`, in the JSON of `inspect` and `diagnose` and from
  `gguf.streamed_bytes()`, no longer includes the per-layer token embedding, the position
  table or multi-token-prediction layers. `bytes_per_token` follows it. If you subtract any
  of these yourself, remove that step, or they come off twice.
- The README and the reports no longer say that every token reads the whole model. It reads
  the weights it uses, which is nearly all of them in most models and about half in some.
- The README installs with `pipx` or a virtual environment first and says how to get either
  one. Plain `pip` answers `externally-managed-environment` on current Debian, Ubuntu and
  Homebrew systems.

### Fixed
- Bytes per token for Gemma 3n, the Gemma 4 E models and others built like them.
  `per_layer_token_embd.weight` was counted as read in full for every token. It is an
  embedding table and llama.cpp only looks up rows in it, one per token in the Gemma models,
  so the figure was too high. For the Q4_0 build of Gemma 4 E2B, 2826 MB per token becomes
  1504 MB. `inspect`, `diagnose`, `run`, `advise --measure` and the browser inspector all use
  the corrected count. `inspect` prints the size of the table on a new `not read` line, its
  JSON has a new `per_layer_embedding_bytes` key, and the file size and total tensor size are
  still reported in full. None of the results shipped with the tool used a model that has
  this table.

  Thanks to the [badi](https://github.com/ahuray/badi) project, whose
  [benchmark script](https://github.com/ahuray/badi/blob/main/evaluation/llm-bench/scripts/ceilings.py)
  already made this correction by hand on top of this tool's output.
- Bytes per token for two more kinds of tensor that decode does not read in full. Models with
  neither are counted as before.
  - `position_embd.weight`, the learned position table of GPT-2, StarCoder and some MPT
    models, is a row lookup in llama.cpp. `inspect`, `diagnose` and `advise --measure` leave
    it out. `run` still counts it, as it does the token embedding.
  - Multi-token-prediction (NextN) layers, which GLM 4.5 and 4.6, Hy3, K-EXAONE and the MTP
    builds of Qwen 3.5 and 3.6 carry after their ordinary layers. Current llama.cpp does not
    load them unless asked to (since
    [#26296](https://github.com/ggml-org/llama.cpp/pull/26296), July 2026), and ordinary
    decode does not use them in any version. Every command leaves them out, `run` included. `llama-roofline`
    does not measure decoding with these layers switched on, which does read them.

  `inspect` prints a `not read` line for each, and its JSON has the new keys
  `position_embedding_bytes` and `nextn_bytes`.

  Every file that changed among the 47 public files checked for this release, in MB per
  token. The other 26 give the same figure as 0.2.4. Mixture-of-experts figures (marked MoE)
  are still upper bounds. The full list, with repositories, revisions and exact byte counts,
  is in [docs/bytes-per-token-0.2.5.csv](docs/bytes-per-token-0.2.5.csv).

  | file | reason | 0.2.4 | now |
  |---|---|---:|---:|
  | Gemma 3n E2B Q8_0 (ggml-org) | per-layer embedding | 4781.6 | 2642.5 |
  | Gemma 3n E4B Q8_0 (ggml-org) | per-layer embedding | 7346.7 | 4851.1 |
  | Gemma 3n E4B Q4_K_M (unsloth) | per-layer embedding | 4532.5 | 2770.9 |
  | Gemma 4 E2B Q4_0 (ggml-org) | per-layer embedding | 2825.7 | 1504.5 |
  | Gemma 4 E2B Q8_0 (ggml-org) | per-layer embedding | 4951.7 | 2456.1 |
  | Gemma 4 E2B Q4_K_M (unsloth) | per-layer embedding | 3090.9 | 1476.1 |
  | Gemma 4 E4B Q4_0 (ggml-org) | per-layer embedding | 4575.0 | 2989.5 |
  | Gemma 4 E4B Q4_K_M (unsloth) | per-layer embedding | 4961.3 | 3023.6 |
  | Nemotron 3.5 Bolt E4B UD-Q2_K_XL (unsloth) | per-layer embedding | 3726.3 | 2140.8 |
  | Qwen3.8 Flash Next Q8_0 (unsloth, MoE) | per-layer embedding | 187538.6 | 133138.3 |
  | GPT-2 Q4_K_M (mradermacher) | position table | 89.4 | 86.2 |
  | GPT-2 XL Q4_K_M (mradermacher) | position table | 1134.7 | 1128.2 |
  | StarCoderBase 1B TACO Q4_K_M (mradermacher) | position table | 791.3 | 724.1 |
  | StarCoderBase 7B Q4_K_M (DevQuasar) | position table | 4752.3 | 4618.1 |
  | GLM 4.5 Air Q2_K (unsloth, MoE) | prediction layer | 45109.1 | 43642.0 |
  | GLM 4.6 Q4_K_M (unsloth, MoE) | prediction layer | 215136.7 | 212560.8 |
  | Hy3 Q4_K_M (bartowski, MoE) | prediction layer | 181874.7 | 179761.0 |
  | K-EXAONE 236B Q4_K_M (LGAI-EXAONE, MoE) | prediction layer | 142934.3 | 142606.1 |
  | Qwen3.6 35B A3B MTP UD-Q4_K_M (unsloth, MoE) | prediction layer | 22112.1 | 21583.2 |
  | Qwen3.5 9B MTP fine-tune Q4_K_M (DavidAU) | prediction layer | 6396.9 | 6245.9 |
  | Qwen3.6 27B MTP fine-tune Q4_K_M (DavidAU) | prediction layer | 17772.4 | 17321.1 |

  With its prediction layer left out, the MTP build of Qwen3.6 35B gives exactly the figure
  of the build that has no such layer. None of the results shipped with the tool, and no
  number in the README or the docs, used a model in this table.
- `diagnose` listed and benchmarked a model twice when two of the places it searches
  overlap, for example when it was started in the directory that holds `models`. Each file
  is now used once, however many paths, symlinks or hard links lead to it, and the same goes
  for models named on the command line.
- `diagnose`, `run` and `advise --measure` size tensors of a type this version does not know
  from their offsets, as `inspect` already did. Until now they fell back to the size of the
  whole file for such a model.
- A symlink to the first part of a split model, under another name or in another directory,
  now leads to the model. llama.cpp cannot open it through the link.
- No fit is printed unless at least two of the models read a different number of bytes per
  token. The duplicate above used to produce a "fit across 2 models" with an R^2 of 0.
- When every benchmark fails, `diagnose` no longer calls the report "the shareable one". It
  says that nothing was measured, and the report lists the error for each model. The exit
  code was already 1 in this case and still is.

## [0.2.4] - 2026-12-30

### Added
- `membw.measure` now reports `foreign_cpu_fraction`, the share of the machine's total CPU
  capacity used by other processes while the ceiling was being measured. Above 10% the
  result carries `contended: True`, `busiest_other_processes` and a `warning`. This covers
  the gap the comment beside `STABILITY_THRESHOLD` already named: competition that lasts
  for the whole measurement depresses every repetition equally, so stability stays high
  while the ceiling is wrong. Measured case: on a Galaxy M21 running Android's background
  dexopt job, the same kernels with the same arguments read 6.35 GB/s against 9.32 GB/s on
  the same quiet device, 32% low, at stability 0.85 and 0.87. That job runs at nice 10,
  which yields the CPU but not memory bandwidth, and Android schedules it when the device
  is idle and charging, which is the state you create in order to benchmark a phone.

  Works on Linux, Android and Windows: it divides by the aggregate CPU counter, which
  already sums over every logical processor, so the platform's units cancel and no clock
  rate or core count is needed. Process names come from `/proc` and so are Linux and
  Android only; Windows still reports the fraction. The key is `None` when no counter could
  be read, or when one moved backwards during the window, which Windows counters do,
  because a check that cannot run must not look like a check that passed.

  For calibration: idle Pi 5 0.017, Windows laptop in ordinary desktop use 0.205 to 0.228,
  Android with dexopt around 0.6. A shared CI runner is flagged as well, which is correct;
  the two stability tests now pin the machine state so they test stability rather than
  whatever else the runner happens to be doing.
- `SECURITY.md`: what the tool reads and runs, and how to report a problem privately.

### Changed
- Remote `inspect` retries a dropped connection four times, waiting 0.5, 1, 2 and 4 s,
  instead of twice; a reset partway through a response body is now retried as well,
  rather than ending the run with a traceback.
- README: the substitution table notes that the fallback type depends on the llama.cpp
  build (Qwen's own Q2_K and Q3_K_M files carry IQ4_NL where the table's build wrote
  Q4_0, at the same bits per weight).
- Package metadata gives the licence as the SPDX expression `MIT` with `license-files`
  (PEP 639) instead of the deprecated table and classifier, which setuptools warned about
  on every build; the build now needs setuptools 77 or later.

### Documentation
- Every public function and class now has a docstring (22 were missing), so `help()` and
  generated API docs cover the whole library surface.
- README: a "Tests and getting help" section with the commands to run the suite and where
  questions, bugs and contributions go.

### Fixed
- A GGUF header whose array claims an impossible element count (for example 2**62)
  now ends in a `GGUFError` ("implausible array length") instead of an uncaught
  `ValueError` from `describe()` and `read_tensors()`, or an `OverflowError` in the
  browser inspector. An array skip that runs past the end of the file is now reported
  as truncation even when it is the last thing in the header; before, the parse
  succeeded with a data section beyond the end of the file. Local files, `BytesIO`
  and remote `inspect` all take this path.

## [0.2.3] - 2026-10-13

### Added
- `inspect` reads models it does not have locally: `hf:OWNER/REPO[@REV]/FILE.gguf`, a
  Hugging Face `blob/` or `resolve/` link, or any https URL whose server honours HTTP
  range requests. Only the header is fetched (8.4 MB of the 491 MB Qwen2.5-0.5B Q4_K_M
  file), in 4 MB blocks with two retries. `HF_TOKEN` is used for gated repositories and is
  sent to huggingface.co only. A missing file prints the repository's file list URL; a
  401 or 403 says the repository is gated; a server that ignores ranges is refused rather
  than downloaded.
- `inspect --json` prints the summary as data, and `inspect --peak-bw GBS` adds the decode
  ceiling the file implies at that bandwidth.
- GGUF types: NVFP4, Q1_0 and Q2_0 (current llama.cpp), and the Arm-repacked
  Q4_0_4_4, Q4_0_4_8 and Q4_0_8_8 that late-2024 builds wrote and that are still on the
  Hub. Each layout except Q2_0 was checked against the tensor offsets of a real file.
- A tensor of a type newer than this release is sized from the tensor offsets, exact to
  within the alignment padding, and the report says so, instead of the per-token figure
  going missing.
- `llama_roofline.inspection`: the summary and text report of `inspect`, standard
  library only, so the browser inspector runs the same code as the CLI.
- A documentation site, https://manunicholasjacob.com/llama-roofline/, built from the
  README, `docs/`, the results gallery, CONTRIBUTING and this changelog by
  `tools/build_site.py` and published by a Pages workflow.
- GGUF Inspector, the `inspect` report in a web page
  (https://manunicholasjacob.com/llama-roofline/inspector.html): a local file's header is
  read in the browser, a Hub file's through range requests, and the page runs this
  package's `gguf.py` and `inspection.py` in Pyodide. `?model=hf:...` links share a
  result. `tools/build_site.py --space DIR` writes it as a static Hugging Face Space.
- Issue templates for a GGUF type it cannot size and for feature requests, a pull
  request template, and a CONTRIBUTING section on adding a GGUF type.

### Changed
- Errors for files that are not GGUF say what the file is: safetensors, a zip
  checkpoint, pre-GGUF GGML, a saved Hugging Face web page, a Git LFS pointer, an empty
  file, GGUF version 1, or a version newer than the tool. A file cut off inside its
  header says it looks like an incomplete download.

### Fixed
- `inspect` on the first part of a split model read that part only. It now reads every
  part, and says which part is missing if one is.

## [0.2.2] - 2026-10-12

### Added
- Ollama model names are accepted wherever a GGUF path is, as `ollama:NAME[:TAG]`
  (for example `llama-roofline inspect ollama:qwen2.5:7b`). Ollama stores each model as a
  plain GGUF blob named by its digest; the name is resolved through the local manifest
  (`$OLLAMA_MODELS`, else `~/.ollama/models`) and `inspect` prints the name rather than
  the digest. An unknown name is reported by name, with the directory searched,
  and exit code 2.
- README: a quickstart that needs no llama.cpp build (`inspect` reads only the file
  header), pipx and uv install lines, and a BibTeX entry. PyPI page: project URLs,
  keywords and a classifier.

### Changed
- `advise` ships the Raspberry Pi 5 (Cortex-A76) measurements only. On any other CPU,
  including Intel hybrid laptops, it says there is no shipped measurement for that core
  and points at `advise --measure`, which benchmarks the user's own files.
- The `advise` report for the shipped measurements prints speed, streamed bandwidth and
  perplexity. The streaming-envelope column, the energy column and the bullets built on
  them are no longer printed or written to `--json`; the data file is unchanged.
- `advise --measure` points at the one core the shipped rankings cover.
- `advise --plan` explains its refusal of an already quantized source with llama.cpp's
  own `--allow-requantize` warning.
- `inspect`: when the labelled type is the majority of a file, the note says "The rest
  is ..." instead of "Most of it is ...".
- Report, README and documentation wording tightened to what the shipped measurements
  show.

### Fixed
- On Windows 11 24H2 and later, which no longer ship `wmic`, the CPU was reported as
  "Intel64 Family 6 Model ..." and the physical core count was missing, so `advise` could
  not identify the core and the default thread sweep was built from logical cores only
  (1, 10, 20 instead of 1, 7, 14, 20 on an i7-12700H). The brand string now comes from the
  registry and the core count from CIM.
- `advise` on a detected core with no rows in the matrix raised `IndexError`; it now
  falls through to the measure-it-yourself report.

### Removed
- Launch-planning notes and the 0.2.0 release-notes essay under `docs/`. The changelog is
  the record of changes.

## [0.2.1] - 2026-10-03

A patch release: no change to any measurement, fit or advice. It makes bad input fail
at once with a usage message, tests and declares Python 3.14, and corrects the citation
metadata.

### Fixed
- Numeric options are checked when the command line is parsed. `--threads 1,x` raised a
  `ValueError` traceback; `--threads 0` was dropped without a word; `--n-prompt 0` was
  accepted and only failed inside the benchmark loop, after the bandwidth measurement had
  already run. Worst, `membw --membw-reps 0` printed a ceiling of 0.00 GB/s with no kernel
  and no thread count and told the user to pass `--peak-bw 0.00` to `run`. Thread lists
  (`--threads`, `--threads-sweep`) must now be comma-separated whole numbers of at least 1,
  and `--reps`, `--n-prompt`, `--n-gen`, `--membw-mb`, `--membw-reps` and
  `advise --threads` must be at least 1. Each is a one-line usage error with exit code 2.
  `membw.measure()` also refuses `reps < 1`, for callers using it as a library.
- `llama-roofline report` on a JSON file that is not a results file failed with an
  `AttributeError` traceback when the file held a list, and printed a blank report card
  with exit code 0 when it held an empty object. It now says the file is not a
  llama-roofline results file and exits 2.
- `silicon.detect(cpu_override=...)` answered from the host instead of from the name it was
  given. It replaced the CPU string but still picked its branch from `platform.machine()`, so
  an Intel override on an Apple silicon runner fell into the arm64 path and went looking for
  `/proc/cpuinfo`. Three tests failed on `macos-latest` and three more passed there for the
  wrong reason, asserting that a CPU yields no cores while never reaching the x86 logic they
  exist to check. An override now settles the ISA from the name and reads nothing off the
  running system. No user-visible change: `cpu_override` is not exposed on the CLI.
- The README and CITATION.cff gave the v0.1.0 version DOI as the one to cite for the
  v0.2.0 release. They now give `10.5281/zenodo.22131998`, the DOI Zenodo minted for
  v0.2.0. The concept DOI is unchanged.

### Changed
- Python 3.14 is tested in CI on Linux, macOS and Windows and declared in the package
  classifiers. The suite also passes on 3.14 with `DeprecationWarning` raised as an error.
  CI moves to `actions/checkout@v5` and `actions/setup-python@v6`.
- `tools/verify_wheel.py` reads the expected version from `pyproject.toml` instead of
  hard-coding it, so the installed-package job checks the version being released rather
  than the previous one.
- Releases are uploaded to PyPI by `.github/workflows/publish.yml` through Trusted
  Publishing, with no API token anywhere. It refuses to publish when the release tag and
  `pyproject.toml` disagree.

## [0.2.0] - 2026-08-23

### Added, second pass
- `llama-roofline advise --plan <model-f16.gguf>` prints the `llama-quantize` commands
  that build a set worth comparing, and refuses when pointed at a file that is already
  quantized. Most people have one file per model rather than several formats of one, which
  makes `--measure` a size comparison; it now says so instead of presenting one as the
  other. The source has to be unquantized so that every file in the set comes from the same
  weights.
- `tools/verify_wheel.py` installs the built wheel and sdist into throwaway environments,
  runs the commands that need packaged data from a directory that is not the checkout, and
  asserts the matrix was loaded from site-packages. A new CI job runs it on Linux and
  Windows. A checkout has that CSV on disk whether or not the build carries it, so the
  whole suite can pass while every installed copy fails.
- Both the measured report and the unmeasured-silicon path now end with where to send the
  result.

### Added, third pass
- `gguf.composition()` measures how much of a file is the type its name claims, over the
  repeating layers, plus the effective bits per weight. `inspect` leads with it. At 0.5B,
  of eight formats built from one FP16 source, three contain the type they are named after;
  Q3_K_M and Q2_K contain none of it; Q4_K_M is 12% Q4_K and stores 5.52 bits per weight
  against a nominal 4.5. At 1.5B the same recipes reach 58 to 100% on-label.
- The shipped matrix gains `on_label_pct` and `bits_per_weight` per row, and `advise` warns
  where it prints a table that effect confounds.
- The 1.5B rows are normalised by streamed bytes parsed from the artifacts rather than by
  file size, so the two scales are finally comparable. The builder cross-checks its own
  parse against the study's published 0.5B streamed sizes and refuses to build if they
  disagree by more than 1%.

### Changed, second pass
- The `llama-bench` not-found error leads with `brew`, `winget` and `conda-forge`, which
  llama.cpp documents, and with the prebuilt release archives, rather than with a cmake
  line. It also says that Ollama and LM Studio bundle llama.cpp without exposing
  `llama-bench`, which is the wrong assumption to leave someone holding.
- `inspect` on a directory or glob that matches nothing is an error rather than silence.


Three new commands, and the tool now answers the question people actually arrive with
rather than the one the roofline literature asks.

### Added
- `llama-roofline diagnose`. No flags. It looks for GGUF files in the usual places and in
  `$LLAMA_MODELS`, picks up to three that span the size range so the slope can be fitted,
  finds `llama-bench`, measures the memory ceiling, sweeps threads, and prints the answer
  in words: whether decode is bandwidth-bound, what this machine's ceiling is for that
  model in tokens per second, what thread count to use, and what running every thread
  costs. It also writes `diagnosis.md` for pasting into an issue.
- `llama-roofline advise`. Ranks GGUF quantization formats for the CPU core this machine
  has, from a shipped matrix of 98 measurements across an Arm Cortex-A76, an Intel Golden
  Cove P-core and an Intel Gracemont E-core, at two model scales, with Raspberry Pi PMIC
  energy and perplexity on the same artifacts. The report states its evidence level per core (measured here, same core design,
  extrapolated from a relative, or nothing), and on unmeasured silicon it refuses to guess
  and shows how to measure instead. `--measure` builds the ranking from your own files.
- `llama-roofline inspect`. Prints a GGUF file's per-tensor type map, the bytes decode
  reads per token, and how much of that is the output head. A format label names a recipe,
  not a type: in a canonical Qwen2.5-0.5B Q4_K_M file only 12% of the repeating-layer
  bytes are Q4_K, because the embedding dimension does not divide by 256.
- The GGUF reader now parses the tensor table, not just the header key/value block, and
  computes bytes streamed per token. Checked against an external result: given the eight
  canonical artifacts from a published format study, it returns every streamed size the
  study reported to within 0.2%.

### Changed
- `diagnose` counts bytes per token as the tensors decode actually reads, excluding the
  token embedding because generation looks up one row of it rather than streaming it. That
  is 18 to 22% below the file size on a 0.5B model and the gap is format-dependent.
  `run` keeps the resident-size convention so that the published fits this tool reproduces
  keep reproducing; `diagnose --file-bytes` makes the two agree.
- The package is on PyPI, so the README installs from there instead of from git.

### Fixed
- `--ctx` passed `-c` to llama-bench, which current builds reject outright, so any run
  using the flag failed and measured nothing. llama-bench has no context-size option; it
  sizes the context from `-p`, `-n` and `-d`. Replaced by `--depth`, which maps to `-d`
  (generate with N tokens already in the KV cache). Regression tests assert the built
  argv never contains `-c`, `--ctx` or `--n-ctx`.
- A run in which every model failed to load exited 0, so a script checking the exit code
  would have read it as a success. It now returns 1, while still writing the output.
- llama.cpp's backend-loading banners buried the actual error in a multi-line stderr dump
  per failure. `summarize_stderr()` drops the banners and collapses the real error to one
  line.

### Documented
- Measured where the weights-only roofline stops holding, instead of asserting it. With
  the KV cache pre-filled, decode falls to 39% (0.5B) and 45% (1.5B) of its empty-cache
  throughput at 8k context, and the 0.5B model reaches 13% at 32k. The falloff is far
  steeper than the extra KV bytes alone predict, so it is attention work over the cache,
  not just more streaming. See METHOD.md section 7 and the README's Long context section.
- METHOD.md section 4 now explains the two byte conventions and why they differ, and a new
  section 8 documents where the quantization rankings come from and the four rules that
  keep them honest.

### Tests
- 172 tests, up from 77. The new ones cover the tensor-table parser against synthetic GGUF
  files, silicon detection across nine CPU strings including the two that must NOT match
  (Core Ultra and pre-hybrid Intel), the advisor's logic, and the shipped matrix against
  the published table it came from. Reports are asserted to be plain ASCII.
- CI's no-dependency job now also proves `advise` and the GGUF reader work without numpy.

## [0.1.0] - 2026-08-07

First release.

### Added
- `llama-roofline run`: benchmarks GGUF models through `llama-bench` across a thread
  sweep, fits the decode roofline `tok/s = BW_eff / model_bytes`, and writes a report
  card, a Markdown summary, a roofline figure, and machine-readable JSON.
- `llama-roofline membw`: portable memory-bandwidth ceiling microbenchmark
  (`sum`, `max` and `dot` read kernels plus `copy` for context), reporting the best
  read-only result as a measured lower bound on peak.
- `llama-roofline report`: re-render a report or figure from a saved results JSON.
- Minimal GGUF metadata reader: architecture, quantization type, context length, and
  mixture-of-experts detection. MoE models are flagged and excluded from the fit,
  because only the active experts are read per token.
- Multi-part (sharded) GGUF handling: shards collapse to one model and the size sums
  across every part.
- Thread-knee detection, prefill-versus-decode scaling analysis (reported as the median
  across models, so one thrashing single-thread run cannot become the headline), and a
  size and quantization frontier.
- Stability check on the bandwidth measurement: every repetition is recorded and the
  median compared against the best. Best-of-N cannot detect constant contention, so a busy
  machine would otherwise report a silently-too-low ceiling and silently-too-high
  utilisation. Disagreement above 25% is reported as an unstable measurement.
- `llama-roofline report --reanalyze` re-runs the analysis over stored measurements with
  the current version of the tool, leaving the raw llama-bench numbers untouched.
- Honest reporting when measured decode bandwidth exceeds the microbenchmark ceiling:
  the ceiling is a lower bound, so the utilisation figures are reported as lower bounds
  rather than as an impossible ">100% of peak".
- Sample results from an Intel i7-12700H (DDR5) and a Raspberry Pi 5 (LPDDR4X).

### Known limitations
- CPU inference is the primary target. GPU offload is detected and warned about, but the
  ceiling measured is system RAM, not VRAM.
- Bytes-per-token is approximated by the model's resident size. This is exact for a dense
  transformer at short context and an overestimate once the KV cache grows large.
- Energy and DVFS analysis is not included in this release.
