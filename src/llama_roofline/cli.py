"""Command-line interface.

    llama-roofline run --models ~/models/*.gguf
    llama-roofline membw
    llama-roofline report results.json --markdown report.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
import time
import urllib.parse
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import (BYTES_ACCOUNTING, SCHEMA_VERSION, __version__, advisor, bench, gguf,
               inspection, membw, remote, report, roofline, silicon, sysinfo)

SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def _eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


# --------------------------------------------------------------------------- argument types
# Checked when the command line is parsed, so a typo fails in a second with a usage
# message rather than as a traceback, or after a minute of measuring, or not at all.

def positive_int(text: str) -> int:
    """argparse type: an integer of at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def thread_list(text: str) -> List[int]:
    """argparse type: comma-separated thread counts, each at least 1, sorted, no repeats."""
    counts = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"thread counts are comma-separated whole numbers, got {part!r} in {text!r}")
        if value < 1:
            raise argparse.ArgumentTypeError(f"a thread count must be at least 1, got {value}")
        counts.add(value)
    if not counts:
        raise argparse.ArgumentTypeError(f"no thread counts in {text!r}")
    return sorted(counts)


# --------------------------------------------------------------------------- models

# Ollama stores each model as a plain GGUF blob named by its digest, so every read-only
# command works on it once the name is resolved. Remembered so reports can print the
# name the user typed instead of a 64-character digest.
OLLAMA_NAMES: Dict[str, str] = {}
_OLLAMA_MODEL_LAYER = "application/vnd.ollama.image.model"


def ollama_models_dir() -> str:
    """Where Ollama keeps manifests and blobs: $OLLAMA_MODELS, else ~/.ollama/models."""
    return os.environ.get("OLLAMA_MODELS") or os.path.join(
        os.path.expanduser("~"), ".ollama", "models")


def resolve_ollama(ref: str) -> str:
    """Turn an Ollama model name such as ``qwen2.5:7b`` into the path of its GGUF blob.

    Accepts ``name``, ``name:tag``, ``namespace/name:tag`` and
    ``registry/namespace/name:tag``; the tag defaults to ``latest``, the namespace to
    ``library`` and the registry to ``registry.ollama.ai``, as in ``ollama pull``.
    Returns the unresolved reference unchanged when no manifest is found, so the caller
    reports it the same way as any other missing file.
    """
    name, _, tag = ref.partition(":")
    tag = tag or "latest"
    parts = [p for p in name.split("/") if p]
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library"] + parts
    elif len(parts) == 2:
        parts = ["registry.ollama.ai"] + parts
    root = ollama_models_dir()
    manifest = os.path.join(root, "manifests", *parts, tag)
    try:
        with open(manifest, "r", encoding="utf-8") as f:
            layers = json.load(f).get("layers", [])
    except (OSError, ValueError):
        return "ollama:" + ref
    for layer in layers:
        if layer.get("mediaType") == _OLLAMA_MODEL_LAYER:
            digest = str(layer.get("digest", "")).replace(":", "-")
            path = os.path.abspath(os.path.join(root, "blobs", digest))
            OLLAMA_NAMES[path] = f"{name}:{tag}"
            return path
    return "ollama:" + ref


def _not_a_file(path: str) -> str:
    """The message for a model argument that is not a readable file."""
    i = path.find("ollama:")
    if i >= 0:
        ref = path[i + len("ollama:"):]
        return (f"error: no Ollama model named {ref} under "
                f"{os.path.join(ollama_models_dir(), 'manifests')} "
                "(`ollama list` shows the names you have pulled)")
    return f"error: not a file: {path}"


def file_identity(path: str) -> Any:
    """A key that is equal for two paths exactly when they lead to the same file.

    Device and inode number, which follow symlinks and are shared by hard links, and the
    size, because some network file systems give two files one number. Where there is no
    inode number, the resolved path.
    """
    try:
        st = os.stat(path)
        if st.st_ino:
            return (st.st_dev, st.st_ino, st.st_size)
    except OSError:
        pass
    return os.path.normcase(os.path.realpath(path))


def loadable_path(path: str) -> str:
    """The path llama.cpp can load the model from: the target, for a link to a split model.

    llama.cpp finds the other parts by the name of the first one and in its directory. A
    link to part 1 with another name, or alone in a directory, leads to a model that is
    whole and cannot be opened through the link.
    """
    if os.path.islink(path):
        real = os.path.realpath(path)
        if SHARD_RE.match(os.path.basename(real)) and (
                not SHARD_RE.match(os.path.basename(path)) or total_model_bytes(path) is None):
            return real
    return path


def expand_model_args(patterns: List[str]) -> List[str]:
    """Turn files, directories and globs into a de-duplicated list of GGUF paths.

    Multi-part models are represented by their first shard only: llama.cpp loads the
    remaining shards automatically, and benchmarking each part separately is meaningless.
    """
    found: List[str] = []
    for pat in patterns:
        if pat.startswith("ollama:"):
            found.append(resolve_ollama(pat[len("ollama:"):]))
            continue
        pat = os.path.expanduser(pat)
        if os.path.isdir(pat):
            found.extend(sorted(glob.glob(os.path.join(pat, "*.gguf"))))
        elif any(ch in pat for ch in "*?["):
            found.extend(sorted(glob.glob(pat)))
        else:
            found.append(pat)

    out: List[str] = []
    seen = set()
    for p in found:
        ap = loadable_path(os.path.abspath(p))
        m = SHARD_RE.match(os.path.basename(ap))
        if m and m.group("idx") != "00001":
            continue  # non-first shard: skip, the first one stands for the whole model
        key = file_identity(ap)
        if key not in seen:
            seen.add(key)
            out.append(ap)
    return out


def total_model_bytes(path: str) -> Optional[int]:
    """File size, summing every shard of a multi-part model."""
    m = SHARD_RE.match(os.path.basename(path))
    if not m:
        try:
            return os.path.getsize(path)
        except OSError:
            return None
    total = 0
    stem, n = m.group("stem"), int(m.group("total"))
    for i in range(1, n + 1):
        shard = os.path.join(os.path.dirname(path), f"{stem}-{i:05d}-of-{n:05d}.gguf")
        try:
            total += os.path.getsize(shard)
        except OSError:
            return None
    return total


# --------------------------------------------------------------------------- entries

def new_model_entry(path: str) -> Dict[str, Any]:
    """Describe one GGUF before any benchmarking, from its own header."""
    desc = gguf.describe(path)
    file_bytes = total_model_bytes(path) or desc.get("file_bytes")
    entry: Dict[str, Any] = {
        "name": os.path.splitext(os.path.basename(path))[0],
        "path": path,
        "file_bytes": file_bytes,
        "quant": desc.get("quant"),
        "arch": desc.get("arch"),
        "n_params": desc.get("n_params"),
        "is_moe": desc.get("is_moe", False),
        "n_expert": desc.get("n_expert"),
        "gguf_metadata_ok": desc.get("metadata_ok"),
        "runs": [],
    }
    # Bytes actually read per token, when the tensor table can be parsed. Multi-part
    # models keep the resident-size convention, so they get no "streamed" total, but what
    # resident_bytes() takes off that size can be in any part.
    try:
        parts = _read_local(path)
    except InspectError:
        if entry["is_moe"]:
            entry["experts"] = {"estimate": False, "reason": "its tensor table could not be read"}
        return entry
    tensors = inspection.sized_tensors(parts)
    kv = parts[0][0]
    experts = gguf.expert_reads(tensors, kv)
    entry["is_moe"] = experts is not None
    if experts:
        entry["experts"] = experts
    per_layer = gguf.per_layer_embedding_bytes(tensors)
    if per_layer:
        entry["per_layer_embedding_bytes"] = per_layer
    nextn = gguf.nextn_bytes(tensors)
    if nextn:
        entry["nextn_bytes"] = nextn
    if not SHARD_RE.match(os.path.basename(path)):
        stream = gguf.streamed_bytes(tensors, kv)
        if stream:
            stream.pop("experts", None)  # the entry has them
            entry["streamed"] = stream
            entry["type_map"] = gguf.type_map(tensors)
    return entry


def resident_bytes(entry: Dict[str, Any]) -> Tuple[Optional[int], str]:
    """(bytes per token, where they came from) by the resident-size convention.

    The whole model as llama-bench reports it, or the file size, less three things that are
    counted there and are not a rounding error: the per-layer token embedding of Gemma 3n
    and Gemma 4 E models, which can be half the file and of which one row is read per
    token, multi-token-prediction layers, which are not loaded at all, and the experts that
    a token is not routed to. None if that last number is not known.
    """
    size = entry.get("model_size") or entry.get("file_bytes")
    source = "llama-bench model_size" if entry.get("model_size") else "file size"
    experts = entry.get("experts")
    if experts and experts["reason"]:
        return None, source
    less = [(entry.get(key) or 0, what) for key, what in (
        ("per_layer_embedding_bytes", "the per-layer token embedding"),
        ("nextn_bytes", "the multi-token-prediction layers"))]
    if experts:
        less.append((experts["bytes"] - experts["bytes_read"], "the experts a token does not use"))
    off = sum(n for n, _ in less)
    if size and size > off > 0:
        return size - off, source + " less " + " and ".join(what for n, what in less if n)
    if experts and off:
        return None, source  # the size cannot be of the whole model
    return size, source


def absorb_run(entry: Dict[str, Any], r: Dict[str, Any]) -> None:
    """Fold one llama-bench result into the model's entry."""
    entry["runs"].append(r)
    # llama-bench reports the resident tensor size; prefer it over the file size.
    if r.get("model_size") and not entry.get("model_size"):
        entry["model_size"] = r["model_size"]
    if r.get("model_n_params") and not entry.get("n_params"):
        entry["n_params"] = r["model_n_params"]
    if r.get("model_type") and not entry.get("model_type"):
        entry["model_type"] = r["model_type"]
    for k in ("n_gpu_layers", "gpu_info"):
        if k in r:
            entry[k] = r[k]


# --------------------------------------------------------------------------- run

def cmd_run(args: argparse.Namespace) -> int:
    """Run the full sweep (``llama-roofline run``): ceiling, llama-bench thread sweep, fit, report and figure.

    Returns the process exit code.
    """
    quiet = args.quiet

    def say(*a):
        if not quiet:
            print(*a, flush=True)

    paths = expand_model_args(args.models)
    missing = [p for p in paths if not os.path.isfile(p)]
    for p in missing:
        _eprint(f"error: model not found: {p}")
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        _eprint("error: no GGUF models to benchmark. Pass --models with files, a directory, "
                "or a glob.")
        return 2

    try:
        binary = bench.find_llama_bench(args.llama_bench)
    except bench.BenchNotFound as exc:
        _eprint(f"error: {exc}")
        return 3
    say(f"llama-bench : {binary}")

    system = sysinfo.collect()
    threads = args.threads or sysinfo.default_thread_sweep()
    say(f"machine     : {system.get('cpu')} ({system.get('logical_cores')} logical cores)")
    say(f"threads     : {threads}")
    say(f"models      : {len(paths)}")

    # ---- ceiling
    mem: Dict[str, Any] = {}
    peak: Optional[float] = args.peak_bw
    if args.peak_bw:
        mem = {"peak_read_GBs": args.peak_bw, "source": "user-supplied (--peak-bw)"}
        say(f"\nceiling     : {args.peak_bw:.1f} GB/s (supplied)")
    elif args.skip_membw:
        say("\nceiling     : skipped (--skip-membw); utilisation will be unavailable")
    else:
        say("\n[1/2] measuring memory bandwidth ceiling ...")
        try:
            mem = membw.measure(
                working_set_mb=args.membw_mb, reps=args.membw_reps,
                ram_bytes=system.get("ram_bytes"),
                progress=(None if quiet else
                          lambda nt, row: print(
                              f"      {nt:>3} threads: read {max(row['sum'], row['max'], row['dot']):6.1f} GB/s"
                              f"   copy {row['copy']:6.1f} GB/s", flush=True)),
            )
            peak = mem["peak_read_GBs"]
            say(f"      -> ceiling {peak:.1f} GB/s "
                f"({mem['best_kernel']} kernel, {mem['best_threads']} threads)")
            if mem.get("warning"):
                _eprint(f"warning: {mem['warning']}")
        except membw.NumpyMissing as exc:
            _eprint(f"warning: {exc}")

    # ---- benchmarks
    say(f"\n[2/2] benchmarking {len(paths)} model(s) x {len(threads)} thread setting(s) ...")
    models: List[Dict[str, Any]] = []
    build_info: Dict[str, Any] = {}
    t_start = time.time()

    for path in paths:
        entry = new_model_entry(path)
        desc_quant = entry.get("quant")
        say(f"\n  {entry['name']}  ({(entry.get('file_bytes') or 0) / 1e6:.0f} MB"
            + (f", {desc_quant}" if desc_quant else "")
            + (", MoE" if entry["is_moe"] else "") + ")")

        for t in threads:
            try:
                r = bench.bench_model(
                    binary, path, threads=t, n_prompt=args.n_prompt, n_gen=args.n_gen,
                    reps=args.reps, depth=args.depth, gpu_layers=args.gpu_layers,
                    extra_args=args.bench_arg, timeout=args.timeout,
                )
            except bench.BenchError as exc:
                _eprint(f"    t={t}: FAILED -- {exc}")
                entry.setdefault("error", str(exc))
                continue
            absorb_run(entry, r)
            if not build_info and r.get("build_number"):
                build_info = {k: r.get(k) for k in
                              ("build_number", "build_commit", "backends", "gpu_info", "cpu_info")}

            dec, pre = r.get("decode_ts"), r.get("prefill_ts")
            bw = (dec * (resident_bytes(entry)[0] or 0) / 1e9) if dec else None
            line = (f"    t={t:<3} decode {dec:7.2f} tok/s   prefill {pre or 0:8.1f} tok/s")
            if bw:
                line += f"   {bw:6.2f} GB/s"
                if peak:
                    line += f"  ({100 * bw / peak:.0f}% of ceiling)"
            say(line)

        entry["bytes_per_token"], entry["bytes_source"] = resident_bytes(entry)
        models.append(entry)

    analysis = roofline.analyze(models, peak)
    if mem.get("warning"):
        analysis["warnings"].insert(0, mem["warning"])
    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_version": __version__,
        "bytes_accounting": BYTES_ACCOUNTING,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t_start, 1),
        "system": system,
        "llama_cpp": {**bench.bench_version(binary), **build_info},
        "settings": {
            "threads": threads, "n_prompt": args.n_prompt, "n_gen": args.n_gen,
            "reps": args.reps, "depth": args.depth, "gpu_layers": args.gpu_layers,
            "extra_bench_args": args.bench_arg,
        },
        "membw": mem,
        "analysis": analysis,
    }

    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    json_path = args.json or os.path.join(outdir, "roofline.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    text = report.render(results)
    print("\n" + text)
    with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    md_path = args.markdown or os.path.join(outdir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report.render_markdown(results) + "\n")

    written = [json_path, os.path.join(outdir, "report.txt"), md_path]
    if not args.no_plot:
        try:
            from . import plot
            png = plot.roofline_figure(results, os.path.join(outdir, "roofline.png"))
            written.append(png)
        except Exception as exc:  # plotting must never sink a good measurement
            _eprint(f"note: plot skipped ({exc})")

    print("  wrote:")
    for w in written:
        print(f"    {w}")

    # Files were still written (the failures are worth keeping), but a run where nothing
    # could be measured is not a success, and a script should be able to tell.
    if analysis.get("n_models_ok", 0) == 0:
        _eprint("\nerror: every benchmark failed; no model produced a decode measurement. "
                "Check that the GGUF files load with your llama-bench build.")
        return 1
    return 0


# --------------------------------------------------------------------------- membw

def cmd_membw(args: argparse.Namespace) -> int:
    """Measure and print this machine's memory-read bandwidth ceiling (``llama-roofline membw``).

    Returns the process exit code.
    """
    system = sysinfo.collect()
    print(f"machine: {system.get('cpu')} ({system.get('logical_cores')} logical cores, "
          f"{(system.get('ram_bytes') or 0) / 1e9:.1f} GB RAM)")
    try:
        mem = membw.measure(working_set_mb=args.membw_mb, reps=args.membw_reps,
                            ram_bytes=system.get("ram_bytes"),
                            progress=lambda nt, row: print(
                                f"  {nt:>3} threads   sum {row['sum']:6.1f}   max {row['max']:6.1f}"
                                f"   dot {row['dot']:6.1f}   copy {row['copy']:6.1f}  GB/s",
                                flush=True))
    except membw.NumpyMissing as exc:
        _eprint(f"error: {exc}")
        return 4
    print(f"\nsustained read ceiling: {mem['peak_read_GBs']:.2f} GB/s "
          f"({mem['best_kernel']} kernel @ {mem['best_threads']} threads, "
          f"{mem['working_set_mb']} MB working set)")
    if mem.get("warning"):
        _eprint(f"\nwarning: {mem['warning']}")
    print("this is a measured lower bound on true peak; pass it to `run` with "
          f"--peak-bw {mem['peak_read_GBs']:.2f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"system": system, "membw": mem}, f, indent=2)
        print(f"wrote {args.json}")
    return 0


# --------------------------------------------------------------------------- report

def cmd_report(args: argparse.Namespace) -> int:
    """Re-render the report, and optionally the figure, from a saved results JSON (``llama-roofline report``).

    Returns the process exit code.
    """
    try:
        with open(args.results, "r", encoding="utf-8") as f:
            results = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        _eprint(f"error: could not read {args.results}: {exc}")
        return 2
    if not isinstance(results, dict) or not isinstance(results.get("analysis"), dict):
        _eprint(f"error: {args.results} is not a llama-roofline results file (no analysis "
                "section). `report` takes the roofline.json that `run` or `diagnose` wrote.")
        return 2
    if results.get("schema_version") != SCHEMA_VERSION:
        _eprint(f"warning: results were written by schema v{results.get('schema_version')}, "
                f"this build expects v{SCHEMA_VERSION}")

    if args.reanalyze:
        old = results.get("analysis") or {}
        if not old.get("models"):
            _eprint("error: --reanalyze needs per-model runs, which these results do not have")
            return 2
        results["analysis"] = roofline.analyze(old["models"], old.get("peak_read_GBs"))
        # The bytes per token are kept, so what counted them has to be kept as well.
        results.setdefault("measured_with", results.get("tool_version"))
        results["tool_version"] = __version__
        results["reanalyzed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(args.results, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"reanalyzed with llama-roofline {__version__}, rewrote {args.results}")
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(report.render_markdown(results) + "\n")
        print(f"wrote {args.markdown}")
    if args.plot:
        from . import plot
        try:
            print(f"wrote {plot.roofline_figure(results, args.plot)}")
        except plot.PlotUnavailable as exc:
            _eprint(f"error: no figure: {exc}")
            return 1
    if not args.markdown and not args.plot:
        print(report.render(results))
    else:
        stale = report.measure_again(results)  # also in the text report, among its caveats
        if stale:
            _eprint(f"warning: {stale}")
    return 0


# --------------------------------------------------------------------------- discovery

# Where GGUF files usually end up. Searched in order, two levels deep, first hit wins.
MODEL_DIRS = [
    "models",
    "~/models",
    "~/.cache/llama.cpp",
    "~/.cache/lm-studio/models",
    "~/.lmstudio/models",
    "~/Documents/models",
    "/usr/share/llama.cpp/models",
    "C:/llmpc/models",
]
DISCOVERY_DEPTH = 2

# GGUF files that are not a model llama-bench can measure decode on. By architecture: the
# encoders, draft models and speech models of llama.cpp (src/llama-arch.cpp), the "clip" of
# every projector, and the image models that ComfyUI-GGUF defines.
_KIND_BY_ARCH = {arch: kind for kind, archs in {
    "projector": "clip",
    "encoder": "bert modern-bert nomic-bert nomic-bert-moe neo-bert jina-bert-v2 "
               "jina-bert-v3 eurobert gemma-embedding gemma-embedding2 llama-embed t5encoder",
    "draft model": "gemma4-assistant eagle3 dflash hy_v4_next_dfly",
    "speech model": "wavtokenizer-dec kokoro tiny-voca",
    "image model": "flux sd1 sdxl sd3 aura hidream cosmos ltxv hyvid wan lumina2 qwen_image",
}.items() for arch in archs.split()}
_KIND_BY_TYPE = {"adapter": "adapter", "imatrix": "importance matrix",
                 "mmproj": "projector", "clip-vision": "projector"}
# By name: `llama-server -hf` downloads these beside a model (the sidecars in llama.cpp's
# common/download.cpp). A draft model can have the architecture of an ordinary one.
_KIND_BY_NAME = [(re.compile(r"mmproj", re.IGNORECASE), "projector"),
                 (re.compile(r"^(?:mtp|dflash|eagle3|dspark)-", re.IGNORECASE), "draft model")]


def not_a_text_model(path: str) -> Optional[str]:
    """What a GGUF file is instead of a text model, or None for one worth benchmarking.

    A file whose header cannot be read is not judged: the benchmark reports the reason.
    """
    name = os.path.basename(path)
    for pattern, kind in _KIND_BY_NAME:
        if pattern.search(name):
            return kind
    try:
        kv = gguf.read_general(path)
    except (gguf.GGUFError, OSError, struct.error):
        return None
    arch, kind = (v if isinstance(v, str) else None for v in (
        kv.get("general.architecture"), kv.get("general.type")))
    # "imatrix" in a name is no sign on its own: models quantized with one carry it too.
    if kind in _KIND_BY_TYPE or (arch is None and "imatrix" in name.lower()):
        return _KIND_BY_TYPE.get(kind, "importance matrix")
    if kv["_n_tensors"] == 0:
        return "vocabulary"
    return _KIND_BY_ARCH.get(arch)


def hf_hub_cache() -> str:
    """The Hugging Face hub cache, where ``llama-cli -hf`` and ``hf download`` put files.

    The same variables in the same order as huggingface_hub: the cache itself, then
    HF_HOME, then XDG_CACHE_HOME, then ~/.cache. llama.cpp (common/hf-cache.cpp) does the
    same after LLAMA_CACHE, which ``hub_caches`` adds.
    """
    for var, below in (("HF_HUB_CACHE", ()), ("HUGGINGFACE_HUB_CACHE", ()),
                       ("HF_HOME", ("hub",)), ("XDG_CACHE_HOME", ("huggingface", "hub"))):
        base = os.environ.get(var)
        if base:
            return os.path.join(os.path.expandvars(os.path.expanduser(base)), *below)
    return os.path.join(os.path.expanduser("~/.cache"), "huggingface", "hub")


def hub_caches() -> List[str]:
    """Every directory that can hold a hub cache: $LLAMA_CACHE if set, then the Hub's own.

    llama.cpp uses only the first. Both are searched because ``hf download`` and other
    programs do not know LLAMA_CACHE.
    """
    llama_cache = os.environ.get("LLAMA_CACHE")
    return ([os.path.abspath(os.path.expanduser(llama_cache))] if llama_cache else []) + [
        hf_hub_cache()]


def _mtime(path: str) -> float:
    """Modification time, or 0 for something that has just been deleted or is unreadable."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def hub_models(cache: str) -> List[str]:
    """The GGUF models in a Hugging Face hub cache, by their readable snapshot paths.

    A repository keeps its data in ``blobs``, under hash names, and one directory per
    revision in ``snapshots`` whose files are links into it. Only snapshots are read, so a
    blob is never counted as well as its link. When several revisions hold a file of the
    same name, the one ``refs/main`` points at is used, or else the newest.
    """
    out: List[str] = []
    for repo in sorted(glob.glob(os.path.join(glob.escape(cache), "models--*"))):
        try:
            with open(os.path.join(repo, "refs", "main"), encoding="utf-8") as f:
                main = f.read().strip()
        except (OSError, ValueError):
            main = ""
        revisions = [d for d in glob.glob(os.path.join(glob.escape(repo), "snapshots", "*"))
                     if os.path.isdir(d)]
        revisions.sort(key=lambda d: (os.path.basename(d) == main, _mtime(d)), reverse=True)
        names = set()
        for revision in revisions:
            for path in sorted(glob.glob(os.path.join(glob.escape(revision), "**", "*.gguf"),
                                         recursive=True)):
                name = os.path.relpath(path, revision)
                # A link whose blob is gone, or a split model with a part missing, has no size.
                if name not in names and total_model_bytes(path) is not None:
                    names.add(name)
                    out.append(path)
    return out


def find_models(extra_dirs: Optional[List[str]] = None, limit: int = 200,
                defaults: bool = True) -> List[str]:
    """Look for GGUF files in the usual places, so `diagnose` needs no arguments.

    Shallow on purpose. Walking a home directory to its leaves is slow and finds things
    the user did not mean, and $LLAMA_MODELS covers anywhere unusual. Pass
    ``defaults=False`` to search only the directories given.

    The places overlap: the current directory often holds ``models``, or is the home
    directory. Each file is returned once, under the first path that reached it, however
    many directories, symlinks or hard links lead to it. Files that are not text models
    are returned as well; ``not_a_text_model`` tells them apart.
    """
    roots: List[str] = list(extra_dirs or [])
    if defaults:
        env = os.environ.get("LLAMA_MODELS")
        if env:
            roots.extend(env.split(os.pathsep))
        roots.append(os.getcwd())
        roots.extend(MODEL_DIRS)
        # Before it used the hub's layout, llama.cpp put its downloads straight in here.
        if os.environ.get("LLAMA_CACHE"):
            roots.append(os.environ["LLAMA_CACHE"])

    found: List[str] = []
    seen = set()

    def add(path: str) -> None:
        path = loadable_path(path)
        m = SHARD_RE.match(os.path.basename(path))
        if m and m.group("idx") != "00001":
            return
        key = file_identity(path)
        if os.path.isfile(path) and key not in seen:
            seen.add(key)
            found.append(path)

    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - base_depth >= DISCOVERY_DEPTH:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fn in sorted(filenames):
                if fn.lower().endswith(".gguf"):
                    add(os.path.join(dirpath, fn))
            if len(found) >= limit:
                return found
    if defaults:
        for cache in hub_caches():
            for path in hub_models(cache):
                add(path)
    return found


def that_fit_in_memory(paths: List[str], ram_bytes: Optional[int]) -> List[str]:
    """The models smaller than physical memory, or all of them if that leaves none.

    A larger one is read from disk while it runs, so it would take very long and say
    little about memory. This applies to models found by searching, wherever they were.
    One named on the command line is measured whatever its size.
    """
    if not ram_bytes:
        return paths
    return [p for p in paths if (total_model_bytes(p) or 0) < ram_bytes] or paths


def spread_selection(paths: List[str], count: int) -> List[str]:
    """Pick models spanning the size range, so the roofline slope can be fitted.

    Three files of nearly the same size say nothing about how throughput scales with
    bytes. Smallest, middle and largest do.
    """
    if len(paths) <= count:
        return paths
    sized = sorted(((total_model_bytes(p) or 0, p) for p in paths))
    if count == 1:
        return [sized[0][1]]
    idx = [round(i * (len(sized) - 1) / (count - 1)) for i in range(count)]
    out, seen = [], set()
    for i in idx:
        if i not in seen:
            seen.add(i)
            out.append(sized[i][1])
    return out


# --------------------------------------------------------------------------- diagnose

DIAGNOSE_MAX_MODELS = 3


def cmd_diagnose(args: argparse.Namespace) -> int:
    """Measure this machine and say, in words, what is limiting token generation."""
    quiet = args.quiet

    def say(*a):
        if not quiet:
            print(*a, flush=True)

    if args.models:
        paths = [p for p in expand_model_args(args.models) if os.path.isfile(p)]
        if not paths:
            _eprint("error: none of those paths is a GGUF file.")
            return 2
    else:
        say("looking for GGUF models ...")
        candidates = find_models()
        if not candidates:
            _eprint(
                "error: no GGUF models found.\n"
                "  Pass one:            llama-roofline diagnose path/to/model.gguf\n"
                "  Or point at a set:   llama-roofline diagnose ~/models\n"
                "  Or set LLAMA_MODELS to the directory that holds them.\n"
                "  Searched: " + ", ".join(MODEL_DIRS + hub_caches()))
            return 2
        kinds = {p: not_a_text_model(p) for p in candidates}
        found = [p for p in candidates if kinds[p] is None]
        others = Counter(kind for kind in kinds.values() if kind)
        left_out = ", ".join(f"{n} {kind}" for kind, n in others.most_common())
        if not found:
            _eprint(f"error: found {len(candidates)} GGUF file(s), but no text model "
                    f"({left_out}). Name a file to measure it anyway.")
            return 2
        if others:
            say(f"leaving out {sum(others.values())} file(s) that are not text models "
                f"({left_out})")
        ram = sysinfo.total_ram_bytes()
        fitting = that_fit_in_memory(found, ram)
        if len(fitting) < len(found):
            say(f"leaving out {len(found) - len(fitting)} model(s) larger than this "
                f"machine's memory ({ram / 1e9:.1f} GB)")
        elif ram and (total_model_bytes(found[0]) or 0) >= ram:
            say(f"every model found is larger than this machine's memory ({ram / 1e9:.1f} "
                "GB), so they will be read from disk and the result says little about memory")
        paths = spread_selection(fitting, DIAGNOSE_MAX_MODELS)
        say(f"found {len(found)} model(s), using {len(paths)}: "
            + ", ".join(os.path.basename(p) for p in paths))

    try:
        binary = bench.find_llama_bench(args.llama_bench)
    except bench.BenchNotFound as exc:
        _eprint(f"error: {exc}")
        return 3

    system = sysinfo.collect()
    if args.threads:
        threads = args.threads
    else:
        threads = sysinfo.default_thread_sweep()
        if args.quick:
            threads = threads[:2] if len(threads) > 2 else threads
    reps = args.reps if args.reps else (1 if args.quick else 3)

    say(f"machine     : {system.get('cpu')} ({system.get('logical_cores')} logical cores)")
    say(f"llama-bench : {binary}")
    say(f"plan        : {len(paths)} model(s) x {len(threads)} thread setting(s), "
        f"{reps} repetition(s)")

    mem: Dict[str, Any] = {}
    peak: Optional[float] = args.peak_bw
    if args.peak_bw:
        mem = {"peak_read_GBs": args.peak_bw, "source": "user-supplied (--peak-bw)"}
    elif args.skip_membw:
        say("\nceiling     : skipped, so there will be no verdict")
    else:
        say("\n[1/2] measuring the memory ceiling ...")
        try:
            mem = membw.measure(reps=(3 if args.quick else 5),
                                ram_bytes=system.get("ram_bytes"))
            peak = mem["peak_read_GBs"]
            say(f"      -> {peak:.1f} GB/s ({mem['best_kernel']} kernel, "
                f"{mem['best_threads']} threads)")
            if mem.get("warning"):
                _eprint(f"warning: {mem['warning']}")
        except membw.NumpyMissing as exc:
            _eprint(f"warning: {exc}")

    say("\n[2/2] benchmarking ...")
    models: List[Dict[str, Any]] = []
    build_info: Dict[str, Any] = {}
    t_start = time.time()
    for path in paths:
        entry = new_model_entry(path)
        say(f"\n  {entry['name']}  ({(entry.get('file_bytes') or 0) / 1e6:.0f} MB"
            + (f", {entry['quant']}" if entry.get("quant") else "")
            + (", MoE" if entry["is_moe"] else "") + ")")
        for t in threads:
            try:
                r = bench.bench_model(binary, path, threads=t, n_prompt=128,
                                      n_gen=(64 if args.quick else 128), reps=reps,
                                      gpu_layers=args.gpu_layers, timeout=args.timeout)
            except bench.BenchError as exc:
                _eprint(f"    t={t}: FAILED -- {exc}")
                entry.setdefault("error", str(exc))
                continue
            absorb_run(entry, r)
            if not build_info and r.get("build_number"):
                build_info = {k: r.get(k) for k in ("build_number", "build_commit",
                                                    "backends", "gpu_info", "cpu_info")}
            say(f"    t={t:<3} decode {r.get('decode_ts') or 0:7.2f} tok/s   "
                f"prefill {r.get('prefill_ts') or 0:8.1f} tok/s")

        # Decode reads the repeating layers and the output head every token and looks up
        # one row of the embedding table, so streamed bytes are the honest denominator
        # when the tensor map parses. `run` keeps the resident-size convention.
        stream = entry.get("streamed")
        if stream and stream.get("streamed_bytes") and not args.file_bytes:
            entry["bytes_per_token"] = stream["streamed_bytes"]
            entry["bytes_source"] = "streamed tensors (GGUF tensor map)" + (
                ", with only the routed share of the experts" if entry.get("experts") else "")
        else:
            entry["bytes_per_token"], entry["bytes_source"] = resident_bytes(entry)
        models.append(entry)

    analysis = roofline.analyze(models, peak)
    if mem.get("warning"):
        analysis["warnings"].insert(0, mem["warning"])
    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_version": __version__,
        "bytes_accounting": BYTES_ACCOUNTING,
        "command": "diagnose",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t_start, 1),
        "system": system,
        "llama_cpp": {**bench.bench_version(binary), **build_info},
        "settings": {"threads": threads, "n_prompt": 128,
                     "n_gen": 64 if args.quick else 128, "reps": reps,
                     "gpu_layers": args.gpu_layers, "quick": bool(args.quick)},
        "membw": mem,
        "analysis": analysis,
    }

    print("\n" + report.render_diagnosis(results))

    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    written = []
    json_path = os.path.join(outdir, "diagnosis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    written.append(json_path)
    md_path = args.markdown or os.path.join(outdir, "diagnosis.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report.render_diagnosis_markdown(results) + "\n")
    written.append(md_path)
    print("  wrote:")
    for w in written:
        print(f"    {w}")
    if analysis.get("n_models_ok", 0) == 0:
        print("  Nothing was measured, so there is no result to share. These files only "
              "keep the errors.")
        _eprint("\nerror: every benchmark failed; no model produced a decode measurement. "
                "Check that these GGUF files load with your llama-bench build.")
        return 1
    print(f"  {os.path.basename(md_path)} is the shareable one: paste it into an issue "
          f"or a forum thread as is.")
    return 0


# --------------------------------------------------------------------------- inspect

class InspectError(Exception):
    """A model that could not be inspected, with the message to print."""


def _shard_names(name: str) -> Optional[List[str]]:
    """Every part's file name for the first part of a split model, else None."""
    m = SHARD_RE.match(name)
    if not m:
        return None
    stem, n = m.group("stem"), int(m.group("total"))
    return [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def _read_local(path: str) -> List[inspection.Part]:
    """The parsed header of a local file, or of every part of a split model.

    Each part of a split model carries its own tensor table, so the first part alone
    would describe a fraction of the model.
    """
    shards = _shard_names(os.path.basename(path))
    paths = ([os.path.join(os.path.dirname(path), s) for s in shards] if shards
             else [path])
    parts: List[inspection.Part] = []
    for i, sp in enumerate(paths):
        if not os.path.isfile(sp):
            raise InspectError(f"error: {os.path.basename(path)} is part 1 of a split model "
                               f"and part {i + 1} is missing: {sp}")
        try:
            with open(sp, "rb") as f:
                kv, tensors = gguf.read_gguf(f)
        except (gguf.GGUFError, OSError, struct.error) as exc:
            raise InspectError(f"error: could not read the tensor table of {sp}: {exc}")
        parts.append((kv, tensors, os.path.getsize(sp)))
    return parts


def _read_remote(ref: str):
    """(parts, display name, header bytes fetched) for a URL or hf: reference."""
    try:
        url, name = remote.resolve(ref)
    except remote.RemoteError as exc:
        raise InspectError(f"error: {exc}")
    shards = _shard_names(os.path.basename(urllib.parse.urlparse(url).path))
    if shards:
        base = url.rsplit("/", 1)[0]
        urls = [f"{base}/{urllib.parse.quote(s)}" for s in shards]
    else:
        urls = [url]
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    parts: List[inspection.Part] = []
    fetched = 0
    for u in urls:
        reader = remote.RangeReader(u, token=token)
        try:
            kv, tensors = gguf.read_gguf(reader)
        except remote.RemoteError as exc:
            raise InspectError(f"error: {exc}")
        except (gguf.GGUFError, struct.error) as exc:
            raise InspectError(f"error: {u}: {exc}")
        finally:
            fetched += reader.bytes_fetched
        parts.append((kv, tensors, reader.size))
    return parts, name, fetched


def inspect_model(source: str) -> Dict[str, Any]:
    """Everything ``inspect`` reports about one model, as data. Raises InspectError."""
    if remote.is_remote(source):
        parts, name, fetched = _read_remote(source)
        return inspection.summarize(parts, name, source, fetched)
    if not os.path.isfile(source):
        raise InspectError(_not_a_file(source))
    name = OLLAMA_NAMES.get(source, os.path.basename(source))
    return inspection.summarize(_read_local(source), name, source)


def cmd_inspect(args: argparse.Namespace) -> int:
    """Show what is actually inside a GGUF file, since the filename does not say."""
    local = [m for m in args.models if not remote.is_remote(m)]
    sources = expand_model_args(local) if local else []
    sources += [m for m in args.models if remote.is_remote(m)]
    if not sources:
        # A directory or glob that matched nothing would otherwise exit 0 with no output,
        # which reads as "there is nothing interesting in there" rather than as a typo.
        _eprint("error: nothing to inspect. "
                + ", ".join(args.models) + " matched no .gguf files.")
        return 2
    rc = 0
    results: List[Dict[str, Any]] = []
    for source in sources:
        try:
            r = inspect_model(source)
        except InspectError as exc:
            _eprint(str(exc))
            rc = 2
            continue
        if args.json:
            if not args.tensors:
                r = {k: v for k, v in r.items() if k != "tensors"}
            if args.peak_bw and r["streamed_bytes"]:
                r["peak_bw_GBs"] = args.peak_bw
                r["ceiling_tok_s"] = args.peak_bw * 1e9 / r["streamed_bytes"]
            results.append(r)
        else:
            print(inspection.render_text(r, __version__, args.tensors, args.peak_bw))
    if args.json:
        print(json.dumps({"tool": "llama-roofline", "version": __version__,
                          "command": "inspect", "models": results}, indent=2))
    return rc


# --------------------------------------------------------------------------- advise

def cmd_advise(args: argparse.Namespace) -> int:
    """Rank quantization formats for the core this machine actually has."""
    try:
        matrix = advisor.load_matrix()
    except advisor.MatrixMissing as exc:
        _eprint(f"error: {exc}")
        return 4

    if args.list_cores:
        print("cores with measurements in this build:")
        for c in advisor.cores(matrix):
            rows = [r for r in matrix if r["core"] == c]
            scales = sorted({r["params_b"] for r in rows})
            threads = sorted({r["threads"] for r in rows})
            print(f"  {c:<14}{rows[0]['core_label']:<30}"
                  f"scales {scales}, threads {threads}, {len(rows)} rows")
        return 0

    if args.plan:
        return _advise_plan(args.plan)

    if args.measure:
        return _advise_by_measuring(args)

    detection = silicon.detect()
    if args.core:
        known = advisor.cores(matrix)
        if args.core not in known:
            _eprint(f"error: no measurements for core '{args.core}'. "
                    f"Known: {', '.join(known)}")
            return 2
        core_infos = [{"core": args.core, "confidence": "forced",
                       "why": "nothing was detected or checked against the local CPU"}]
    else:
        core_infos = detection["cores"]

    advices = [(ci, advisor.advise_core(matrix, ci["core"], params_b=args.scale,
                                        threads=args.threads))
               for ci in core_infos]
    advices = [(ci, a) for ci, a in advices if not a.get("error")]

    text = advisor.render(detection, advices, matrix, __version__)
    print(text)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(advisor.render_markdown(detection, advices, matrix, __version__) + "\n")
        print(f"  wrote {args.markdown}")
    if args.json:
        payload = {"tool_version": __version__, "detection": detection,
                   "advice": [{"core_info": ci, **advisor.exportable(a)}
                              for ci, a in advices]}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"  wrote {args.json}")
    return 0


def _advise_plan(path: str) -> int:
    """Print the commands that turn one unquantized model into a comparable set.

    The step people get wrong is the source. Several quantizations of one model is the
    comparison that isolates the format, and building them from an already-quantized
    file silently measures the intermediate instead.
    """
    if not os.path.isfile(path):
        _eprint(_not_a_file(path))
        return 2
    desc = gguf.describe(path)
    quant = desc.get("quant")
    if not desc.get("metadata_ok") and not quant:
        _eprint(f"error: could not read {path} as a GGUF file. "
                f"Point --plan at the F16 or BF16 GGUF of the model you want to compare.")
        return 2
    print("\n".join(advisor.quantize_plan(path, quant)))
    return 0


def _advise_by_measuring(args: argparse.Namespace) -> int:
    """Build the ranking from the user's own files, which is the only way to be sure."""
    if not args.models:
        _eprint("error: --measure needs models. Point it at several quantizations of the "
                "same model:\n"
                "  llama-roofline advise --measure --models ~/models/llama3-8b-*.gguf")
        return 2
    paths = [p for p in expand_model_args(args.models) if os.path.isfile(p)]
    if len(paths) < 2:
        _eprint("error: --measure needs at least two files to compare. One file has no "
                "ranking.")
        return 2
    try:
        binary = bench.find_llama_bench(args.llama_bench)
    except bench.BenchNotFound as exc:
        _eprint(f"error: {exc}")
        return 3

    threads = args.threads_sweep or sysinfo.default_thread_sweep()[:3]
    system = sysinfo.collect()
    print(f"machine : {system.get('cpu')} ({system.get('logical_cores')} logical cores)")
    print(f"plan    : {len(paths)} file(s) x {len(threads)} thread setting(s)")
    print()

    measured: List[Dict[str, Any]] = []
    for path in paths:
        entry = new_model_entry(path)
        stream = entry.get("streamed")
        print(f"  {entry['name']}")
        unknown = (entry.get("experts") or {}).get("reason")
        if unknown:
            print(f"    no bytes per token: mixture-of-experts, and {unknown}")
        for t in threads:
            try:
                r = bench.bench_model(binary, path, threads=t, n_prompt=128, n_gen=128,
                                      reps=args.reps or 3, timeout=args.timeout)
            except bench.BenchError as exc:
                _eprint(f"    t={t}: FAILED -- {exc}")
                continue
            dec = r.get("decode_ts")
            if not dec:
                continue
            sb = stream["streamed_bytes"] if stream else None
            measured.append({
                "format": entry.get("quant") or entry["name"],
                "name": entry["name"],
                "threads": t,
                "tok_s": dec,
                "streamed_MiB": round(sb / (1024 * 1024)) if sb else None,
                "streamed_GBs": (dec * sb / 1e9) if sb else None,
                "file_MiB": (entry.get("file_bytes") or 0) / (1024 * 1024),
                **({"bytes_unknown": unknown} if unknown else {}),
            })
            print(f"    t={t:<3} decode {dec:7.2f} tok/s")
    if not measured:
        _eprint("\nerror: nothing decoded. Check these files load with your llama-bench.")
        return 1

    print()
    print(advisor.render_measured(system, measured, threads))
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(advisor.render_measured_markdown(system, measured, threads) + "\n")
        print(f"  wrote {args.markdown}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"tool_version": __version__, "system": system,
                       "measured": measured}, f, indent=2)
        print(f"  wrote {args.json}")
    return 0


# --------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    """Build the ``argparse`` parser for every subcommand of the ``llama-roofline`` CLI."""
    p = argparse.ArgumentParser(
        prog="llama-roofline",
        description="What is limiting your llama.cpp token generation? Measure it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "start here:\n"
            "  llama-roofline diagnose                 find your models and answer\n"
            "  llama-roofline diagnose model.gguf      answer for one model\n"
            "  llama-roofline advise                   which quant to run on this core\n"
            "  llama-roofline inspect model.gguf       what is actually inside the file\n"
            "  llama-roofline inspect hf:OWNER/REPO/FILE.gguf   the same, before downloading\n"
            "\n"
            "the longer path:\n"
            "  llama-roofline run --models ~/models/*.gguf\n"
            "  llama-roofline run --models a.gguf b.gguf --threads 1,2,4,8 --reps 5\n"
            "  llama-roofline membw\n"
            "  llama-roofline report out/roofline.json --markdown report.md\n"
        ),
    )
    p.add_argument("--version", action="version", version=f"llama-roofline {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser(
        "diagnose",
        help="one command, no flags: what is limiting token generation here",
        description="Measures this machine's memory ceiling, benchmarks your GGUF "
                    "models, and says in plain words what is holding your tokens per "
                    "second down. With no arguments it looks for models itself.",
    )
    d.add_argument("models", nargs="*", metavar="GGUF",
                   help="GGUF files, directories or globs. Omit and it searches the "
                        "usual places and $LLAMA_MODELS.")
    d.add_argument("--llama-bench", metavar="PATH",
                   help="path to llama-bench (default: $LLAMA_BENCH, PATH, then the "
                        "usual build locations)")
    d.add_argument("--threads", "-t", type=thread_list, metavar="LIST",
                   help="comma-separated thread counts (default: 1, half, physical, "
                        "logical)")
    d.add_argument("--reps", type=positive_int, default=None, metavar="N",
                   help="llama-bench repetitions per test (default: 3, or 1 with --quick)")
    d.add_argument("--quick", action="store_true",
                   help="fewer thread settings, shorter generations, one repetition. "
                        "Faster, noisier.")
    d.add_argument("--peak-bw", type=float, default=None, metavar="GBS",
                   help="skip the microbenchmark and use this ceiling in GB/s")
    d.add_argument("--skip-membw", action="store_true",
                   help="do not measure the ceiling; there will be no verdict")
    d.add_argument("--file-bytes", action="store_true",
                   help="count bytes per token as the whole model rather than the "
                        "tensors decode actually reads. Matches what `run` reports, "
                        "including leaving out a per-layer token embedding, "
                        "multi-token-prediction layers and the experts a token does not "
                        "use.")
    d.add_argument("--gpu-layers", type=int, default=0, metavar="N",
                   help="layers to offload (default: 0, a CPU and system-RAM answer)")
    d.add_argument("--timeout", type=float, default=3600.0, metavar="SEC")
    d.add_argument("--out", "-o", default="llama-roofline-out", metavar="DIR")
    d.add_argument("--markdown", metavar="PATH", help="shareable report path override")
    d.add_argument("--quiet", "-q", action="store_true")
    d.set_defaults(func=cmd_diagnose)

    a = sub.add_parser(
        "advise",
        help="which quantization format to run on this machine's cores",
        description="Ranks GGUF quantization formats for the CPU core this machine "
                    "has, from measurements on an Arm Cortex-A76 (Raspberry Pi 5). On "
                    "anything else it says so instead of guessing, and --measure builds "
                    "the ranking from your own files.",
    )
    a.add_argument("--core", metavar="NAME",
                   help="force a core instead of detecting one (see --list-cores)")
    a.add_argument("--list-cores", action="store_true",
                   help="show which cores this build has measurements for")
    a.add_argument("--threads", type=positive_int, default=None, metavar="N",
                   help="advise for this thread count (default: the fastest measured)")
    a.add_argument("--scale", type=float, default=None, metavar="B",
                   help="model size in billions of parameters (default: 0.5)")
    a.add_argument("--plan", metavar="GGUF",
                   help="given one unquantized model, print the llama-quantize commands "
                        "that build a set worth comparing, and what to do with it")
    a.add_argument("--measure", action="store_true",
                   help="ignore the shipped matrix and benchmark your own files")
    a.add_argument("--models", "-m", nargs="+", metavar="GGUF",
                   help="files to benchmark with --measure; several quantizations of "
                        "one model is the useful case")
    a.add_argument("--threads-sweep", type=thread_list, metavar="LIST",
                   help="thread counts for --measure (default: 1, half, physical)")
    a.add_argument("--reps", type=positive_int, default=None, metavar="N")
    a.add_argument("--llama-bench", metavar="PATH")
    a.add_argument("--timeout", type=float, default=3600.0, metavar="SEC")
    a.add_argument("--markdown", metavar="PATH", help="also write a shareable Markdown copy")
    a.add_argument("--json", metavar="PATH", help="also write the machine-readable form")
    a.set_defaults(func=cmd_advise)

    i = sub.add_parser(
        "inspect",
        help="what a GGUF file actually contains, which its name does not tell you",
        description="Prints the per-tensor type map, how many bytes decode reads per "
                    "token, and how much of that is the output head. Two files with the "
                    "same format label can hold different types and decode at very "
                    "different speeds; this is how you tell them apart.",
    )
    i.add_argument("models", nargs="+", metavar="GGUF",
                   help="GGUF files, directories or globs; ollama:NAME[:TAG]; or "
                        "hf:OWNER/REPO/FILE.gguf or an https URL, of which only the "
                        "header is fetched (set HF_TOKEN for gated repositories)")
    i.add_argument("--tensors", action="store_true", help="list every tensor")
    i.add_argument("--peak-bw", type=float, default=None, metavar="GBS",
                   help="also print the decode ceiling this file implies at this memory "
                        "bandwidth in GB/s (`llama-roofline membw` measures yours)")
    i.add_argument("--json", action="store_true",
                   help="print the result as JSON instead of the text report")
    i.set_defaults(func=cmd_inspect)

    r = sub.add_parser("run", help="benchmark models and produce the roofline report")
    r.add_argument("--models", "-m", nargs="+", required=True,
                   metavar="GGUF", help="GGUF files, directories, or globs")
    r.add_argument("--llama-bench", metavar="PATH",
                   help="path to the llama-bench binary (default: $LLAMA_BENCH, PATH, "
                        "then common build locations)")
    r.add_argument("--threads", "-t", type=thread_list, metavar="LIST",
                   help="comma-separated thread counts (default: 1, half, physical, logical)")
    r.add_argument("--n-prompt", type=positive_int, default=128, metavar="N",
                   help="prompt tokens for the prefill test (default: 128; must be > 0)")
    r.add_argument("--n-gen", type=positive_int, default=128, metavar="N",
                   help="tokens to generate for the decode test (default: 128)")
    r.add_argument("--reps", type=positive_int, default=3, metavar="N",
                   help="llama-bench repetitions per test (default: 3)")
    r.add_argument("--depth", type=int, default=None, metavar="N",
                   help="generate with N tokens already in the KV cache (llama-bench -d). "
                        "Use this to see how far your decode falls off the weights-only "
                        "roofline at a realistic context length. Note llama-bench has no "
                        "context-size flag; it sizes the context from these values itself.")
    r.add_argument("--gpu-layers", type=int, default=0, metavar="N",
                   help="layers to offload (default: 0 -- a CPU/system-RAM roofline. Use -1 "
                        "for llama.cpp's automatic offload, but note the ceiling measured here "
                        "is system RAM, not VRAM)")
    r.add_argument("--bench-arg", action="append", default=None, metavar="ARG",
                   help="extra argument passed through to llama-bench (repeatable)")
    r.add_argument("--timeout", type=float, default=3600.0, metavar="SEC",
                   help="per-invocation timeout (default: 3600)")
    r.add_argument("--peak-bw", type=float, default=None, metavar="GBS",
                   help="skip the microbenchmark and use this ceiling in GB/s")
    r.add_argument("--skip-membw", action="store_true",
                   help="do not measure the ceiling (utilisation will be unavailable)")
    r.add_argument("--membw-mb", type=positive_int, default=None, metavar="MB",
                   help="microbenchmark working set (default: 512 MB, capped at RAM/8)")
    r.add_argument("--membw-reps", type=positive_int, default=5, metavar="N",
                   help="microbenchmark repetitions (default: 5)")
    r.add_argument("--out", "-o", default="llama-roofline-out", metavar="DIR",
                   help="output directory (default: ./llama-roofline-out)")
    r.add_argument("--json", metavar="PATH", help="results JSON path override")
    r.add_argument("--markdown", metavar="PATH", help="Markdown report path override")
    r.add_argument("--no-plot", action="store_true", help="skip the PNG figure")
    r.add_argument("--quiet", "-q", action="store_true", help="only print the final report")
    r.set_defaults(func=cmd_run)

    m = sub.add_parser("membw", help="measure this machine's memory-bandwidth ceiling only")
    m.add_argument("--membw-mb", type=positive_int, default=None, metavar="MB")
    m.add_argument("--membw-reps", type=positive_int, default=5, metavar="N")
    m.add_argument("--json", metavar="PATH", help="write the measurement to this file")
    m.set_defaults(func=cmd_membw)

    rep = sub.add_parser("report", help="re-render a report from a saved results JSON")
    rep.add_argument("results", metavar="RESULTS_JSON")
    rep.add_argument("--markdown", metavar="PATH")
    rep.add_argument("--plot", metavar="PNG")
    rep.add_argument("--reanalyze", action="store_true",
                     help="re-run the analysis over the stored per-model measurements with "
                          "this version of the tool, and rewrite the results file. Use after "
                          "upgrading; the raw llama-bench numbers are never changed.")
    rep.set_defaults(func=cmd_report)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point of the ``llama-roofline`` command. Returns the process exit code.

    ``argv`` defaults to ``sys.argv[1:]``; Ctrl-C returns 130.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        _eprint("\ninterrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
