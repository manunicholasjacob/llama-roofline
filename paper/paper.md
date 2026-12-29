---
title: 'llama-roofline: measuring whether local LLM decode is limited by memory bandwidth'
tags:
  - Python
  - llama.cpp
  - large language models
  - roofline model
  - memory bandwidth
  - benchmarking
  - edge inference
authors:
  - name: Manu Nicholas Jacob
    orcid: 0009-0007-6589-6572
    affiliation: 1
affiliations:
  - name: Independent Researcher, United States
    index: 1
date: 8 February 2027
bibliography: paper.bib
---

# Summary

When a large language model (LLM) runs on a typical computer, it generates text one token at a time. For each token, it reads the model's weights from main memory. On most CPUs, this memory traffic, rather than the arithmetic, determines generation speed. `llama-roofline` is a command-line tool and Python library that checks this behaviour on the user's own machine. It measures the machine's memory-read bandwidth, benchmarks the user's model files with `llama-bench`, which is included with llama.cpp [@llamacpp], and fits the relationship

$$
\text{tokens/s} = BW_{\text{eff}} / \text{bytes per token}
$$

across the tested models. It produces a short report explaining whether generation is bandwidth-bound, how close it comes to the machine's measured ceiling, which thread count to use, and which quantization formats have been measured to help.

# Statement of need

Local LLM throughput is easy to measure but difficult to interpret. If a model generates a particular number of tokens per second on a laptop, Raspberry Pi, or phone, the user cannot tell from that number alone whether the hardware is being used efficiently or what change might make generation faster. The roofline model [@williams2009roofline] addresses this kind of question for numerical kernels by comparing achieved performance with a measured hardware ceiling. For single-stream decode, the comparison reduces to one ratio: each token reads the model weights once and does not reuse them [@pope2022scaling; @yuan2024llm].

`llama-roofline` makes this ratio measurable without requiring special hardware access. It does not need performance counters, root privileges, or a compiled benchmark, and it runs on Linux, macOS, Windows, and single-board computers. Its intended users include researchers reporting CPU or edge-inference results who want to check whether their numbers are physically plausible, as well as practitioners deciding whether a faster CPU, additional threads, or a smaller quantization format will help. The tool grew out of a study of LLM decoding on a 2 GB Raspberry Pi 5. It can reproduce the fit reported in that study using the raw data included in the repository.

# State of the field

Existing roofline tools are useful, but they address a different problem. LIKWID [@treibig2010likwid] and the Empirical Roofline Toolkit [@lo2015roofline] measure machine ceilings and kernel performance using hardware counters or purpose-built kernels. The cache-aware roofline [@ilic2014cache] further refines the ceilings. These tools are aimed at HPC kernels on systems where analysts control the software stack. They do not parse GGUF model files or account for how llama.cpp processes a token. LLM-Viewer, released alongside a survey of LLM inference [@yuan2024llm], applies roofline analysis to LLMs using model shapes and hardware datasheet values. It therefore predicts performance rather than measuring it. `llama-bench` reports throughput but does not provide a ceiling for comparison, while STREAM [@mccalpin1995stream] measures a ceiling without knowing anything about the model.

We considered whether this functionality should be added to one of those projects. The measurement requires three components to work together: a portable memory-bandwidth microbenchmark, a GGUF tensor-table reader, and a driver for `llama-bench`. Adding GGUF parsing and an LLM-specific report to an HPC counter tool, or adding a bandwidth benchmark to llama.cpp, would place each feature in a project whose existing users may not need it. A small standalone package that uses llama.cpp's own benchmark, while giving it credit, keeps every reported number traceable to the engine that users already run.

# Software design

The package follows the two sides of the roofline equation. The `membw` module measures the memory-bandwidth ceiling using read-only NumPy [@harris2020numpy] kernels (`sum`, `max`, and `dot`) running across a thread pool. It also reports a copy kernel, but excludes it from the ceiling because write-allocate traffic would make its result less representative of decode, which only reads. The resulting ceiling is therefore a lower bound. If measured decode exceeds it, the report explains this rather than displaying utilisation above 100%. The module retains every repetition and samples CPU time used by other processes, allowing it to flag a ceiling measured while the machine is busy.

The `gguf` module reads the GGUF format using only the Python standard library. It parses the tensor table and calculates the bytes actually streamed per token during decode: the repeating layers and output head, but not the token-embedding table, from which decode reads only one row. The module supports local files and remote files accessed through HTTP range requests. This means a model hosted on the Hugging Face Hub can be inspected without downloading its weights. Because the reader uses only the standard library, it also runs in the browser through Pyodide as a static inspection page. The `bench` module runs `llama-bench` and parses its JSON output. The `roofline` module uses least squares through the origin to fit throughput against inverse bytes per token, reports $R^2$, and excludes mixture-of-experts models because their per-token traffic is not equal to the model file size.

Two further design decisions reflect a preference for results users can trust over broader but less reliable coverage. The analysis core has no third-party imports. NumPy is used only for measuring the bandwidth ceiling, and Matplotlib [@hunter2007matplotlib] only for plotting. A CI job also runs the tool with both packages absent. The quantization advisor (`llama-roofline advise`) uses a bundled measurement matrix from one Arm core, including perplexity results. On hardware for which it has no data, it does not guess; it offers to benchmark the user's own files instead.

# Research impact statement

Arm features `llama-roofline` in one of its Learning Paths, a tutorial that explains how to determine whether language-model generation is memory-bound on an Arm CPU [@armlearningpath]. The author wrote the tutorial, which Arm reviewed and published in 2026. Readers install the tool, measure their machine's memory ceiling, and use the resulting report to select thread counts for generation and prompt processing.

In December 2026, the embedded-systems publication CNX Software drew on the tool's Raspberry Pi 5 report in an article explaining why text generation can be faster with two cores than with four [@cnx2026].

The tool originated in a study of language models running on a 2 GB Raspberry Pi 5. The study's data is included in the repository, and the test suite reproduces the fitted bandwidth of 10.69 GB/s. A second example examines an x86 laptop, where the seven tested models reached between 65% and 97% of the measured memory ceiling. Both examples provide raw results, allowing readers to inspect and verify the fit themselves.

# AI usage disclosure

Generative AI was used in developing this software and preparing the paper. From August through December 2026, the author used Anthropic's Claude models (mainly Claude Opus 4.8, Opus 5 and Opus 5.5) through the Claude Code agent to write and refactor code, create tests and documentation, and prepare an initial paper draft. The author designed the method and ran every measurement reported in the repository on his own hardware. He also reviewed, edited, and validated all AI-assisted code, tests, documentation, and text before release. Every throughput and bandwidth figure in the documentation comes from a recorded run, and the test suite checks the analysis by reproducing a reported fit.

# Acknowledgements

All throughput measurements were produced using llama.cpp and its `llama-bench` tool. The author thanks the contributors to those projects. This work received no financial support.

# References
