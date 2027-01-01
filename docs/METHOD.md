# Method

What the tool measures, how, and where it stops being true.

## 1. The model

A dense transformer generating tokens one at a time has to read its weights from memory
for every token it produces: all of them, except for tables that are only looked up
(section 4). There is no reuse to exploit: a single token's forward pass touches each weight
it uses exactly once, so the arithmetic intensity of decode is close to one
multiply-accumulate per weight loaded. That is deep in the memory-bound region of a
roofline diagram, and it means throughput is set by how fast bytes arrive:

```
decode tok/s  =  BW_eff / bytes_per_token
```

where `BW_eff` is the memory bandwidth the inference engine actually achieves.

Prefill is the opposite. Processing a prompt of N tokens is a matrix-matrix product: the
same weights are reused across all N positions, so arithmetic intensity scales with N and
prefill lands in the compute-bound region. This is why the two phases respond so
differently to adding cores, and why the report treats them separately.

The consequence people care about: on a memory-bound machine, **halving the bytes halves
the time per token**. Quantization is not a tradeoff between speed and memory, it is the
same lever pulled once.

## 2. Measuring the ceiling

`llama-roofline membw` measures the achievable streaming-read rate. Portability rules out
shipping a compiled STREAM binary, so the tool uses numpy ufuncs, which run in C with the
GIL released, over disjoint slices in a thread pool.

Three read-only kernels run, because no single one saturates every machine:

| kernel | operation | bytes counted | why it is here |
|---|---|---|---|
| `sum` | `a[s:e].sum()` | `n` | one stream, but the reduction can bottleneck on the accumulator |
| `max` | `a[s:e].max()` | `n` | one stream, no accumulation dependency |
| `dot` | `np.dot(a[s:e], b[s:e])` | `2n` | two streams through BLAS, usually the fastest |

`copy` (`b[s:e] = a[s:e]`) is also run and reported, but it is **excluded from the
ceiling**: a write-allocating store pulls the destination line into cache before
overwriting it, so copy moves more traffic than its nominal byte count and would inflate
the number relative to what decode actually does, which is pure reading.

The ceiling is the best read-only result across all kernels and thread counts. The
working set defaults to 512 MB, capped at one eighth of system RAM so a 2 GB board does
not get pushed into swap, and each measurement is a best-of-N to reject scheduler noise.

**Run it on an idle machine.** Best-of-N rejects a single unlucky repetition, but it cannot
save you from *constant* contention: if something else is using the machine throughout,
every repetition is depressed and the "best" is simply wrong, which makes the ceiling too
low and every utilisation percentage too high. Measured on one laptop, the same
microbenchmark returned 50.7 GB/s on an idle machine and 14.1 GB/s while a package install
was finishing. To catch this the tool records every repetition and compares the median to
the best; when they disagree by more than 25% it reports the measurement as unstable and
tells you to re-run or supply `--peak-bw`.

**This number is a lower bound and the tool says so.** Hand-written SIMD kernels in
llama.cpp can and do stream faster than numpy. When measured decode bandwidth comes out
above the ceiling, the report prints a warning explaining that the percentages are lower
bounds rather than reporting an impossible ">100% of peak". If you have a real STREAM
number for your machine, pass it with `--peak-bw` and every percentage tightens.

## 3. Measuring throughput

Everything comes from the user's own `llama-bench`, invoked as:

```
llama-bench -m MODEL -t THREADS -p N_PROMPT -n N_GEN -r REPS -o json
```

`llama-bench` is the only measurement path in llama.cpp that is non-interactive, reports
prefill and generation separately, and already handles warmup and repetitions. A record
with `n_prompt > 0, n_gen == 0` is prefill; `n_gen > 0, n_prompt == 0` is decode.

Two details that are easy to get wrong:

- **`-p 0` is not used.** Some llama.cpp builds report a spuriously low generation rate
  when the prompt length is zero. The tool always runs a real prompt (128 tokens by
  default) alongside generation, and refuses `--n-prompt 0`.
- **`llama-cli` is never used.** It can block on interactive input even with generation
  flags set, which turns a scripted benchmark into a hang.

Each model is measured across a thread sweep (1, half the physical cores, all physical
cores, all logical cores, by default). The best decode result across the sweep is the
model's operating point; the thread knee is the smallest count within 2% of that best.

## 4. Bytes per token

There are two conventions in this tool and the difference between them is not cosmetic.

**`run` uses the model's resident size.** It prefers `model_size` from llama-bench's own
JSON and falls back to the file size on disk, summed across shards for a multi-part GGUF.
The two differ by one or two percent, mostly GGUF metadata. This is the convention the
reported fits that this tool reproduces were computed with, and `run` keeps it so that
the reproduction keeps working. A tool that quietly stops reproducing its own reference
result has lost the only correctness check it has.

**`diagnose` counts the tensors decode actually reads.** It parses the GGUF tensor table
and sums the repeating layers plus the output head. The token embedding is excluded,
because generating a token looks up one row of it rather than streaming the whole matrix,
unless the model ties the embedding to the output head, in which case that one tensor is
the output projection, is streamed in full, and is counted. A learned position table
(`position_embd.weight`, in GPT-2, StarCoder and some MPT models) is a row lookup as well and
is excluded. So are the two items described below.
On a 0.5B model that removes 18 to 22% of the file, and the amount removed is
format-dependent, so it changes which format looks efficient and not just by how much.

The second convention is the more accurate account of decode traffic, which is why the
newer command uses it, and `diagnose --file-bytes` switches back when you want the two
commands to agree.

**Both leave out a per-layer token embedding.** Gemma 3n and the Gemma 4 E models store a
second embedding table, `per_layer_token_embd.weight`, with one row per vocabulary entry.
llama.cpp fetches it with `ggml_get_rows` (`build_inp_per_layer` in `src/models/gemma3n.cpp`
and `src/models/gemma4.cpp`), so one row is read per token, however large the table is. In a
Q4_0 Gemma 4 E2B it is 1321 MB of a 2841 MB file: counting it as read would give a ceiling
about half the real one. The projections beside it (`per_layer_model_proj`, `inp_gate`,
`proj`, and the AltUp projections of Gemma 3n) are matrix multiplications and stay counted.
The file size and the total tensor size are still reported in full.

**Both leave out multi-token-prediction layers.** GLM 4.5, the MTP builds of Qwen 3.5 and
others store one or more extra blocks (`blk.N.nextn.*` and the rest of block `N`) that guess
the token after next for speculative decoding. Current llama.cpp does not load them unless
asked to (`load_mtp` in `llama_model_default_params` is false, since pull request 26296 in
July 2026), and ordinary decode does not run them in any version, but `model_size` in llama-bench's JSON includes them. With speculative decoding
switched on they are read, and this tool does not model that.

**Both count only the experts a token uses.** A mixture-of-experts model keeps the experts of
a layer in one tensor per projection: `ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps`, or
`ffn_gate_up_exps` for the first two in one, with the expert number as the last dimension.
llama.cpp multiplies by them with `ggml_mul_mat_id`, which goes through the experts and skips
those no token was routed to. So one token reads

```
expert bytes read = expert tensor bytes * expert_used_count / expert_count
```

with both counts from the header, and a separate `expert_used_count` for each layer where the
header gives a list. Shared experts (`_shexp`), the router (`ffn_gate_inp`) and everything else
are read in full. Expert tensors inside a prediction layer are already left out with that layer
and do not come off again.

How far to trust it:

- It is a count, not an average. Which experts are read changes from token to token and from
  layer to layer. How many does not, and the experts of one tensor all have the same size.
- The ceiling made from it is an upper bound if what is read comes from memory. An expert that
  is still in the CPU cache from an earlier token does not. That is unlikely when one token
  reads far more than the last-level cache holds, and possible for a small model on a CPU
  with a large cache. A dense model has the same condition.
- It is an estimate, and is marked as one, where the experts of a tensor have different sizes.
  The kaiLLM files that pack experts into `ffn_*_exps.itq.stream` are the known case. The tool
  uses the average size. In one such file (Qwen4 35B A3B chimachima-kaiPTQ Q2_K_S) the average
  is 303 MB of experts per token, and the file's own manifest puts the smallest and largest
  possible at 221 and 440 MB. Together with the 2224 MB read on every token, that is 2445 to
  2664 MB.
- There is no figure, ceiling or verdict if a count is missing or does not fit the tensor
  shapes, or if expert tensors have names this version does not know. GroveMoE's `_chexps` are
  one example: two of the experts a token uses can share one of them.

Versions up to 0.2.5 counted every expert as read for every token.

**Measured.** Six files from three families and three dense controls were run on Kaggle CPU
sessions (Intel Xeon at 2.20 GHz, 4 virtual CPUs, 55 MB of L3) with llama.cpp b13876. Two things
were checked. The first is the count itself: the kernel's accessed bits say which pages of the
mapped model file one decoded token touches, with llama.cpp's weight repacking switched off. The
second is the ceiling: decode speed in `diagnose` against bandwidth divided by the count.

| file | counted, MB | touched, MB | decode tok/s | ceiling tok/s | % of ceiling | % by 0.2.5 |
|---|---:|---:|---:|---:|---:|---:|
| OLMoE 1B 7B Q4_K_M | 741 | 742 | 20.9 to 23.9 | 33.4 to 35.8 | 62 to 67 | 347 to 354 |
| OLMoE 1B 7B Q8_0 | 1259 | 1261 | 15.1 to 17.1 | 19.9 to 21.4 | 76 to 80 | 407 to 440 |
| Granite 3.1 1B A400M Q4_K_M | 272 | 274 | 47.3 to 55.0 | 79.8 to 97.0 | 51 to 61 | 152 to 163 |
| Granite 3.1 1B A400M F16 | 859 | 861 | 22.6 to 23.5 | 29.3 to 31.0 | 76 to 77 | 245 to 345 |
| Granite 3.1 3B A800M Q8_0 | 944 | 947 | 18.5 to 20.5 | 26.5 to 28.1 | 70 to 73 | 260 |
| LFM2 8B A1B Q4_K_M | 962 | 964 | 15.1 to 19.1 | 17.2 to 27.7 | 67 to 88 | 348 to 426 |
| Llama 3.2 1B Q4_K_M (dense) | 800 | 800 | 20.7 to 23.5 | 25.4 to 33.2 | 69 to 81 | 66 to 69 |
| Llama 3.2 1B F16 (dense) | 2472 | 2472 | 7.7 to 9.7 | 9.8 to 10.8 | 79 to 90 | 85 to 90 |
| Qwen2.5 3B Q4_K_M (dense) | 1924 | 1924 | 8.5 to 9.8 | 12.9 to 13.9 | 66 to 71 | 64 to 65 |

The ranges are over three sessions, and over two for 0.2.5.

- A token touches what the count says, to within 0.8%. The small excess is the rounding of each
  expert to whole pages.
- No mixture-of-experts model went above its ceiling. They reach 51 to 88% of it, against 66 to
  90% for the dense controls. With every expert counted, the same runs come out at 152 to 440%,
  which cannot be.
- These are shared machines and the bandwidth readings moved. Most were between 24 and 27 GB/s,
  and a few were far lower while something else was running. The 88% is one of those: its
  ceiling was measured at 16.5 GB/s. One `run` with 0.2.5 measured 15.7 GB/s, and there even the
  dense files came out at 103 to 136%.
- It is one type of processor, and every file here reads at least 270 MB per token, about five
  times what the cache holds. A model small enough for the cache has not been tested.

All rows are in [moe-measured.csv](moe-measured.csv).

The tensor-table parse is checked against an external result rather than against itself.
A separate format study parsed the per-tensor type maps of eight canonical Qwen2.5-0.5B
artifacts and reported their streamed sizes as 317, 330, 330, 332, 334, 374, 477 and
501 MiB. This tool's parser, given the same eight files, returns every one of them to
within 0.2%.

Both conventions are exact for a dense transformer at short context. Two cases differ:

- **Mixture of experts.** Counted as described above. The fit tests the dense case, where a
  token reads nearly the whole model, so these models are plotted with a distinct marker and
  **excluded from the fit** rather than quietly bending the line. In the measurements above
  they reach 51 to 88% of their ceiling.
- **Long context.** The KV cache is read per token too, and it grows with context length.
  At the default 128-token generation it is negligible next to the weights. At long
  context it is not, and the roofline stops predicting throughput. This is measured, not
  asserted: see [Long context](#7-long-context-where-this-model-stops-working) below.

### What the tensor table also tells you

The same parse answers a question the filename cannot: how much of a file is the type its
name claims. `composition()` measures it over the repeating layers, because that is where
`llama-quantize` substitutes and where decode spends its bytes. The output head is excluded
because every recipe chooses it separately and on purpose.

Run over eight Qwen2.5-0.5B artifacts built from one FP16 source, and the same recipes at
1.5B:

| format | 0.5B on-label | 0.5B bits/weight | 1.5B on-label | 1.5B bits/weight |
|---|---:|---:|---:|---:|
| Q4_0 | 100% | 4.50 | 100% | 4.50 |
| Q8_0 | 100% | 8.50 | 100% | 8.50 |
| IQ4_NL | 95% | 4.55 | 95% | 4.54 |
| IQ4_XS | 24% | 4.48 | 95% | 4.30 |
| Q6_K | 24% | 7.93 | not measured | |
| Q4_K_M | 12% | 5.52 | 79% | 4.81 |
| Q3_K_M | 0% | 4.57 | 58% | 3.82 |
| Q2_K | 0% | 4.20 | not measured | |

At 0.5B only three of the eight contain the format they are named after. Two contain none
of it. Q4_K_M stores 5.52 bits per weight against a nominal 4.5, and 70% of its
repeating-layer bytes are Q4_0's neighbour Q5_0. At 1.5B the same recipes land between 58
and 100%, because the embedding dimension grows past the 256 that the k-quant block size
needs and the substitution stops firing.

Two consequences, and the second is the one that matters:

- A comparison between formats at 0.5B is partly a comparison of what the quantizer
  substituted. `advise` says so where it prints such a table rather than leaving the reader
  to find out.
- Small models are where people benchmark quickly, so this is worst exactly where
  quantization comparisons are cheapest to run and most often published.



The same parse is what `inspect` prints, and it answers a question the filename cannot.
A GGUF format label names a quantization recipe, not a tensor type. `llama-quantize`
substitutes a different type per tensor when a shape does not divide evenly by the block
size, and it substitutes different ones depending on whether the file was built from FP16
or requantized from an intermediate. In a canonical Qwen2.5-0.5B Q4_K_M file, 12% of the
repeating-layer bytes are Q4_K and 54% are Q5_0, because the embedding dimension of 896
is not divisible by 256. Two files with the same name can therefore hold different maps
and decode at very different rates, which is what makes `inspect` worth running before
trusting any benchmark that did not pin its artifact.

## 5. The fit

`tok/s = BW * (1/bytes)` is a one-parameter model through the origin, fitted by ordinary
least squares over `x = 1/bytes`:

```
BW = sum(x*y) / sum(x*x)
```

R-squared is computed the standard way, against the mean of y, so it is comparable with a
regression that had an intercept. A tight fit across models of different sizes is the
actual evidence that decode is bandwidth-bound: it says one number, bytes, predicts
throughput. When the fit is loose (R-squared below 0.90 with three or more points) the
report says the setup is not cleanly bandwidth-bound and lists the usual causes.

At least two models are needed. With one model there is no fit, only a single point, and
the report says so instead of drawing a line through it.

## 6. What this does not measure

- **Output quality, on your machine.** Nothing this tool runs evaluates perplexity or task
  accuracy. A Q2 model is faster than a Q8 model and that says nothing about whether it is
  still useful. `advise` does show perplexity, but it comes from the shipped study, on one
  model family at one scale, and it is a property of those artifacts rather than of yours.
- **Energy, on your machine.** Measuring it needs a power rail this tool cannot assume,
  and `advise` prints no energy figures.
- **GPU inference.** Offload is detected and warned about. The ceiling measured is system
  RAM bandwidth; offloaded layers stream from VRAM instead, so the percentages do not
  apply. `--gpu-layers 0` is the default for this reason.
- **Batched or concurrent serving.** Batching amortises the weight read across several
  sequences, which is exactly the escape hatch from this roofline. Single-stream decode
  is the worst case and the case most local users are in.

## 7. Long context: where this model stops working

The weights-only roofline is a short-context result. To find out how short, decode was
measured with the KV cache pre-filled to various depths (`llama-bench -d`, which
`llama-roofline run --depth N` exposes), on an Intel i7-12700H at 8 threads.

**Qwen2.5-0.5B Q4_K_M** (392 MB of weights, 12 KB of KV cache per token)

| context depth | decode tok/s | vs. empty cache | KV cache | predicted, if extra bytes were the whole story |
|---:|---:|---:|---:|---:|
| 0 | 83.6 | **100%** | 0 MB | 100% |
| 512 | 80.5 | **96%** | 6 MB | 98% |
| 2,048 | 62.2 | **74%** | 25 MB | 94% |
| 8,192 | 32.8 | **39%** | 101 MB | 80% |

**Qwen2.5-1.5B Q4_K_M** (980 MB of weights, 28 KB of KV cache per token)

| context depth | decode tok/s | vs. empty cache | KV cache | predicted, if extra bytes were the whole story |
|---:|---:|---:|---:|---:|
| 0 | 38.7 | **100%** | 0 MB | 100% |
| 512 | 37.6 | **97%** | 15 MB | 99% |
| 2,048 | 30.9 | **80%** | 59 MB | 94% |
| 8,192 | 17.5 | **45%** | 235 MB | 81% |

The 0.5B model was measured further still: **23% at 16k and 13% at 32k**, a 7.6x
slowdown from an empty cache.

The KV cache sizes are computed from the GGUF metadata:
`2 (K and V) x n_layer x n_head_kv x head_dim x 2 bytes` at f16.

**The measured falloff is much steeper than KV traffic alone can explain.** If decode were
still purely bandwidth-bound and the only change were extra bytes, throughput would scale
as `weights / (weights + KV)`. That predicts the "if bytes only" column, which is nowhere
near what actually happens. The rest is attention work over the cache, which grows with
context length and is not a streaming-bandwidth cost at all.

Two consequences, both of which the tool states rather than hides:

1. Quote the fitted `BW_eff` and the utilisation percentages as **short-context** numbers.
   They describe generation with an almost-empty cache.
2. If you actually run long contexts, measure at your context length with `--depth`. The
   headline fit will tell you what your setup can do at best, not what it does at 16k.

Making bytes-per-token KV-aware would fix the first-order part of this, but not the
attention term, which is why the fit is restricted to short context rather than patched.

## 8. Where the quantization rankings come from

`advise` does not measure anything on your machine unless you ask it to with `--measure`.
It reads `src/llama_roofline/data/format_matrix.csv`, which holds one row per measurement
with the file that measurement came from in its `source` column, and nothing in it is
averaged across cores.

The measurements are a controlled format study: Qwen2.5-0.5B-Instruct and
Qwen2.5-1.5B-Instruct, quantized from the official FP16 GGUF into eight formats, run
under `llama-bench -p 128 -n 128` with five repetitions on a Raspberry Pi 5 (Cortex-A76),
one format after another. Formats within a few percent of each other are therefore not
reliably ordered, and the report says so. Perplexity is 100 chunks of 512
tokens from a public-domain corpus, measured at 0.5B on the same artifacts, so it is a
property of the file rather than of the core. The dataset is archived at
[10.5281/zenodo.21938812](https://doi.org/10.5281/zenodo.21938812).

Four rules keep the advice honest:

- **One table per measurement.** Every table is one core at one thread count at one model
  scale, and nothing is averaged across cores.
- **The evidence level is stated per core.** Detection distinguishes the exact machine
  measured, a different chip with the same core design, a close relative, and nothing.
  Only the first three produce a table, the third is labelled as extrapolation in the
  output, and the fourth produces the recipe for measuring it yourself instead.
- **Speed is compared at matched bytes.** Ranking Q8_0 against Q4_0 measures size, which
  everyone already knows about. The advisor also reports the spread within the largest
  group of formats that stream within 3% of the same bytes, which is the only comparison
  that isolates what the format itself costs.
- **Absent is not zero.** A core with no shipped rows gets no table and no guess, only the
  recipe for measuring it.

## 9. Provenance

The analysis reimplements, in portable form, the decode-roofline methodology from a study
of LLM inference on a 2 GB Raspberry Pi 5 and an x86 laptop. The tool reproduces that
study's reported fit exactly when handed its raw data: see
`examples/rpi5-cortex-a76/convert_paper_data.py`, which converts the study's raw
measurements and re-analyses them through this tool's own code path.

All throughput numbers come from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT),
without which none of this exists.
