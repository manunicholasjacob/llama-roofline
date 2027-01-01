# Using llama-roofline as a library

The command line is the supported interface and the one the README documents. The functions
below are the pieces it is built from, and they are the ones to call if you want the numbers
without the report. They return plain dictionaries and lists, so nothing downstream has to
know about this package's types.

Every example here runs without numpy or matplotlib installed, which the `no-optional-deps`
CI job checks on each push.

## Read a GGUF file's metadata

`gguf.describe(path) -> dict`

Best-effort description of a GGUF file. It never raises: when the file cannot be read or the
metadata is malformed, it returns the same dictionary with `metadata_ok` false and
`metadata_error` set. Keys: `path`, `name`, `file_bytes`, `arch`, `quant`, `n_params`,
`n_expert`, `n_expert_used`, `context_length`, `is_moe`, `metadata_ok`, `metadata_error`.

```python
from llama_roofline import gguf

info = gguf.describe("qwen2.5-0.5b-instruct-q4_k_m.gguf")
print(info["arch"], info["n_params"], info["file_bytes"])
```

It reads the header only, not the weights.

## Read the per-tensor type map

`gguf.read_tensors(path, max_tensors=100000) -> list[dict]`

Returns one record per tensor with its name, ggml type, shape and size in bytes. This is the
part of the file that determines what it costs to run, and the part the filename does not
describe: two files carrying the same format label can hold different types per tensor
depending on what they were quantized from.

## Break a model down by quantization type

`gguf.composition(tensors, label=None) -> dict | None`

Takes the list from `read_tensors` and groups the repeating layers by type. Returns `None`
when there is nothing to group. Useful keys: `by_type_bytes` and `by_type_pct` (bytes and
percentage per ggml type, largest first), `bits_per_weight`, `repeating_bytes`,
`repeating_tensors`, and, when you pass a `label`, `expected_type`, `on_label_bytes` and
`on_label_pct`, which say how much of the model really is the advertised format.

```python
from llama_roofline import gguf

tensors = gguf.read_tensors("model.gguf")
comp = gguf.composition(tensors, label="Q4_K_M")
print(comp["bits_per_weight"], comp["on_label_pct"])
for ggml_type, pct in comp["by_type_pct"].items():
    print(ggml_type, pct)
```

## Count the bytes read per token

`gguf.streamed_bytes(tensors, kv=None) -> dict | None`

Takes the tensors and the metadata that `gguf.read_gguf(file)` returns. `streamed_bytes` is
what decode reads for one token, `total_bytes` the size of all tensors, and `head_bytes` and
`head_share_pct` describe the output head. Returns `None` when a tensor could not be sized.

Pass the metadata. A mixture-of-experts model needs it, because a token reads only the experts
it is routed to and the metadata says how many that is. The result for such a model has an
`experts` key:

- `count` and `used`: how many experts there are, and how many a token uses in each layer.
  `used` is `[fewest, most]` if the layers differ.
- `bytes` and `bytes_read`: the size of the expert tensors, and the part one token reads.
- `estimate`: true if the experts do not all have one size, which makes `bytes_read` an
  average.
- `reason`: why there is no figure, or `None`. If it is set, `streamed_bytes` is `None`.
- `bytes_per_token_all_experts`: the figure with every expert counted, which is what versions
  up to 0.2.5 returned as `streamed_bytes`.

```python
from llama_roofline import gguf

with open("model.gguf", "rb") as f:
    kv, tensors = gguf.read_gguf(f)
stream = gguf.streamed_bytes(tensors, kv)
if stream and stream["streamed_bytes"]:
    print(14e9 / stream["streamed_bytes"], "tokens per second at 14 GB/s")
```

For a split model, join the tensors of all parts and pass the metadata of the first.

## Measure this machine's memory-bandwidth ceiling

`membw.measure(working_set_mb=None, thread_counts=None, reps=5, ram_bytes=None, progress=None) -> dict`

Runs the read-only microbenchmark and returns the best result across kernels and thread
counts. Keys include `peak_read_GBs`, `best_kernel`, `best_threads`, `by_threads`,
`stability` and `working_set_mb`. The ceiling is a lower bound on what the hardware can do,
for the reasons given in `METHOD.md` section 2, and should be read as one.

```python
from llama_roofline import membw

ceiling = membw.measure(reps=3)
print(ceiling["peak_read_GBs"], ceiling["best_threads"])
```

### Checking the ceiling was measured on an idle machine

Two keys answer that, and they catch different things.

`stability` is the median-to-best ratio over repetitions. Below `STABILITY_THRESHOLD`
(0.75) the result carries `unstable: True` and a `warning`. This catches competition that
comes and goes, because that makes the repetitions disagree.

`foreign_cpu_fraction` is the share of the machine's total CPU capacity used by *other*
processes while the measurement ran. Above `contention.CONTENTION_THRESHOLD` (0.10) the
result carries `contended: True`, `busiest_other_processes` and a `warning`. This catches
the case `stability` cannot: competition that lasts for the whole measurement depresses
every repetition equally, so stability stays high while the ceiling is wrong. On a Galaxy
M21 running Android's background dexopt job, the ceiling read 6.35 GB/s against 9.32 GB/s
on the same quiet device, 32% low, at stability 0.85.

It works on Linux, Android and Windows, because it divides by the aggregate CPU counter,
which already sums over every logical processor, so the platform's units cancel and no
clock rate or core count is needed. `busiest_other_processes` is Linux and Android only,
since it comes from `/proc`; Windows still reports the fraction, which is the useful half.
`foreign_cpu_fraction` is `None` when no counter could be read, or when one moved
backwards during the window, which Windows counters do. `None` means the check could not
run, never that the machine was idle.

A `contended` warning says the machine was busy, not that the number is wrong. What it
costs depends on whether the other work touched memory: two CPU-only spinners on a Pi 5
take the fraction to 0.50 and leave the ceiling unchanged. Treat it as a reason to
re-measure and compare. For calibration: idle Pi 5 0.017, Windows laptop in ordinary
desktop use 0.205 to 0.228, Android with dexopt around 0.6. A shared CI runner is flagged
too, which is correct and worth knowing if you measure ceilings in CI.

```python
ceiling = membw.measure(reps=3)
if ceiling.get("contended") or ceiling.get("unstable"):
    print(ceiling["warning"])
```

## Apply the roofline

`roofline.analyze(models, peak_read_GBs) -> dict`

Given model records and a measured ceiling, returns per-model predictions and an overall
`verdict`, plus `fit`, `models`, `n_models_ok` and `warnings`. Pass `None` as the ceiling to
get the predictions without a verdict. The `verdict` and the `fit` are about the dense models
only. A model record with `is_moe` true is left out of both.

```python
from llama_roofline import roofline

result = roofline.analyze(models, peak_read_GBs=54.3)
print(result["verdict"])
for m in result["models"]:
    print(m["name"], m["decode_ts"])
```

## Assemble an inspection summary

`inspection.summarize(parts, name, source, fetched=None) -> dict`

Builds the summary the `inspect` subcommand prints from the per-file parts of a model,
including split models. `source` records where the bytes came from, so a remote inspection
and a local one produce the same shape. A mixture-of-experts model adds the `experts` key
described above, and its `streamed_bytes` can be `None`.

## Stability

These are the functions the CLI itself calls, so they change when its output changes and not
otherwise. Anything not listed here is internal. If you depend on something else and want it
kept stable, open an issue saying which function and why.
