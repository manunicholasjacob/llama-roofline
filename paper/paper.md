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

When a large language model (LLM) runs on an ordinary computer, it produces text one token
at a time, and for each token it reads every weight of the model from main memory. On most
CPUs that reading, not the arithmetic, sets the speed. `llama-roofline` is a command-line
tool and Python library that checks this on the user's own machine. It measures how fast
the machine can read memory, benchmarks the user's own model files with the `llama-bench`
program that ships with llama.cpp [@llamacpp], and fits the relation
$\text{tokens/s} = BW_{\text{eff}} / \text{bytes per token}$ across those models. The
result is a short report in plain language: whether generation is bandwidth-bound, how
close it runs to the machine's ceiling, which thread count to use, and which quantization
formats have been measured to help.

# Statement of need

Throughput numbers for local LLM inference are easy to produce and hard to interpret. A
user who sees a model generate a certain number of tokens per second on a laptop, a
Raspberry Pi or a phone has no way to tell whether the hardware is being used well, or
what change would make it faster. The roofline model [@williams2009roofline] answers that
kind of question for numerical kernels by comparing achieved performance with a measured
ceiling. For single-stream decode the comparison reduces to one ratio, because decode
reads each weight once per token and reuses nothing [@pope2022scaling; @yuan2024llm].

`llama-roofline` makes that ratio measurable without special hardware access. It needs no
performance counters, no root privileges and no compiled benchmark, so it runs the same
way on Linux, macOS, Windows and single-board computers. Its intended users are
researchers who report edge or CPU inference results and want a check that their numbers
are physically plausible, and practitioners who want to know whether a faster CPU, more
threads or a smaller quantization will help. The tool came out of a study of LLM decode on
a 2 GB Raspberry Pi 5, and it reproduces that study's reported fit from the raw data
shipped in the repository.

# State of the field

Roofline analysis already has good tools, but they answer a different question.
LIKWID [@treibig2010likwid] and the Empirical Roofline Toolkit [@lo2015roofline] measure
machine ceilings and kernel performance with hardware counters or purpose-built kernels,
and the cache-aware roofline [@ilic2014cache] refines the ceilings themselves. These tools
target HPC kernels on systems where the analyst controls the software stack, and they do
not know what a GGUF model file is or how llama.cpp spends a token. LLM-Viewer, released
with a survey of LLM inference [@yuan2024llm], applies the roofline to LLMs analytically,
from model shapes and hardware datasheet figures, so it predicts rather than measures.
`llama-bench` itself reports throughput but no ceiling to compare it with, and
STREAM [@mccalpin1995stream] reports a ceiling but knows nothing about models.

The design question was whether to contribute this to one of those projects. The
measurement needs three things none of them holds together: a portable bandwidth
microbenchmark, a reader for the GGUF tensor table, and a driver for `llama-bench`.
Adding GGUF parsing and an LLM report to an HPC counter tool, or a bandwidth benchmark to
llama.cpp, would put each piece in a codebase whose users do not need it. A small separate
package that depends on llama.cpp's own benchmark, and credits it, keeps every number
traceable to the engine users already run.

# Software design

The package is organised around the two sides of the roofline equation. The `membw`
module measures the bandwidth ceiling with read-only NumPy [@harris2020numpy] kernels
(`sum`, `max` and `dot`) over a thread pool. A copy kernel is reported but excluded,
because write-allocate traffic would inflate it relative to decode, which only reads. The
ceiling is therefore a lower bound, and the report says so whenever measured decode
exceeds it instead of printing a utilisation above 100%. The module also keeps every
repetition and samples the CPU time used by other processes, so a ceiling measured on a
busy machine is flagged rather than trusted.

The `gguf` module is a standard-library reader for the GGUF format that parses the tensor
table and computes the bytes decode actually streams per token: the repeating layers and
the output head, but not the token embedding, of which decode reads a single row. It
reads local files or remote ones through HTTP range requests, so a model on the Hugging
Face Hub can be inspected without downloading its weights, and because it is pure
standard library it also runs in the browser through Pyodide as a static inspector page.
The `bench` module drives `llama-bench` and parses its JSON output; the `roofline` module
fits throughput against inverse bytes per token by least squares through the origin,
reports $R^2$, and excludes mixture-of-experts models, whose per-token traffic is not the
file size.

Two trade-offs shape the rest. The analysis core imports no third-party package: NumPy is
used only to measure the ceiling and Matplotlib [@hunter2007matplotlib] only to draw the
figure, and a CI job runs the tool with both absent. The quantization advisor
(`llama-roofline advise`) answers from a shipped matrix of measurements on one Arm core,
including perplexity, and on silicon it has no data for it declines to guess and offers to
benchmark the user's files instead. Both choices trade breadth for numbers a user can
trust.

# Research impact statement

The tool's first use was as the measurement path of the Raspberry Pi 5 study it came from,
and the repository's examples show the same pipeline on an x86 laptop, where decode ran
between 65% and 97% of the measured ceiling. Releases are archived on Zenodo with a
concept DOI, the package is installable from PyPI, and the documentation site hosts the
in-browser GGUF inspector. The test suite runs on Linux, macOS and Windows, on Python versions from 3.9 to 3.14.

The near-term significance is as a reporting check. Papers and benchmark posts on CPU and
edge LLM inference routinely publish tokens per second without the memory ceiling that
explains them; a one-command measurement of both lets a reader see whether a reported
result is bandwidth-bound and whether it is plausible for the hardware. The results
gallery in the issue tracker exists to widen the advisor's evidence base beyond the one
core it covers today.

# AI usage disclosure

Generative AI was used in building this software and in drafting this paper. The author
used Anthropic's Claude, through the Claude Code agent, between August and December 2026,
to write and refactor code, write tests and documentation, and produce a first draft of
this paper. The author designed the method, ran every measurement reported in the
repository on his own hardware, and reviewed, edited and validated all AI-assisted code,
tests, documentation and text before release. Every throughput and bandwidth figure in the
documentation comes from a recorded run, and the test suite checks the analysis against a
reproduction of a reported fit.

# Acknowledgements

All throughput measurements come from llama.cpp and its `llama-bench` tool; the author
thanks its contributors. This work received no financial support.

# References
