"""Minimal read-only GGUF metadata parser.

We only need the header key/value block -- enough to know the architecture, the
quantization type, the parameter count and (critically) whether the model is a
mixture-of-experts, which changes the bytes-per-token assumption the roofline rests on.
Deliberately dependency-free and defensive: a parse failure is never fatal, the caller
falls back to the file size and to ``llama-bench``'s own metadata.

Format reference: ggml/docs/gguf.md in ggerganov/llama.cpp (GGUF v2/v3).
"""

from __future__ import annotations

import os
import re
import struct
from typing import Any, Dict, List, Optional, Set

MAGIC = b"GGUF"

# GGUF metadata value type enum.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = 0, 1, 2, 3, 4, 5
_FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = 6, 7, 8, 9, 10, 11, 12

_SCALAR_FMT = {
    _UINT8: "<B", _INT8: "<b", _UINT16: "<H", _INT16: "<h",
    _UINT32: "<I", _INT32: "<i", _FLOAT32: "<f", _BOOL: "<?",
    _UINT64: "<Q", _INT64: "<q", _FLOAT64: "<d",
}

# llama.cpp's LLAMA_FTYPE_* enum -> human-readable quant label. Values not listed here
# are reported as ``ftype<N>``; llama-bench's model_type string is the richer source.
FTYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    # 33 to 35 were the Arm-repacked Q4_0 variants, written by llama.cpp builds of late
    # 2024 and still found in files on the Hub; current llama.cpp repacks at load time.
    33: "Q4_0_4_4", 34: "Q4_0_4_8", 35: "Q4_0_8_8",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0",
}

# Fallback: pull a quant label out of the filename when metadata is unavailable.
_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:I?Q\d(?:_[A-Z0-9]+)*)|F16|BF16|F32|MXFP4(?:_MOE)?|TQ\d_\d)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class GGUFError(Exception):
    """Raised when a file is not parseable as GGUF."""


def _not_gguf_message(head: bytes) -> str:
    """Say what a file that is not GGUF probably is, so the fix is obvious."""
    if head[:1] == b"{" or (len(head) >= 9 and head[8:9] == b"{"):
        # safetensors: an 8-byte little-endian header length, then a JSON header.
        return ("not a GGUF file: this looks like safetensors. Convert it with llama.cpp's "
                "convert_hf_to_gguf.py, or download the GGUF build of the model")
    if head[:2] == b"PK":
        return "not a GGUF file: this is a zip archive (a PyTorch checkpoint?)"
    if head[:4] in (b"ggml", b"ggmf", b"ggjt", b"lmgg", b"fmgg", b"tjgg"):
        return ("not a GGUF file: this is the pre-GGUF GGML format, which llama.cpp "
                "dropped in August 2023. Re-convert the model from its original weights")
    if head[:15].lower().startswith((b"<!doctype", b"<html")):
        return ("not a GGUF file: this is a web page. A browser download of a Hugging Face "
                "'blob' link saves the page; use the 'resolve' link instead")
    if head[:24].startswith(b"version https://git-lfs"):
        return ("not a GGUF file: this is a Git LFS pointer, not the model. Run "
                "`git lfs pull`, or download the file itself")
    return f"not a GGUF file (it starts with {head[:4]!r}, not b'GGUF')"


class GGUFTruncated(GGUFError):
    """The data ended inside the header: an incomplete download, or a short read."""


def _read(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise GGUFTruncated("the file ends inside its own header (an incomplete "
                            "download?)")
    return b


def _read_scalar(f, vtype: int) -> Any:
    fmt = _SCALAR_FMT.get(vtype)
    if fmt is None:
        raise GGUFError(f"unknown value type {vtype}")
    return struct.unpack(fmt, _read(f, struct.calcsize(fmt)))[0]


def _read_string(f) -> str:
    (n,) = struct.unpack("<Q", _read(f, 8))
    if n > 64 * 1024 * 1024:  # a sane bound; guards against a mis-seek
        raise GGUFError("implausible string length")
    return _read(f, n).decode("utf-8", errors="replace")


# No real header is anywhere near this long; a count that skips further is corrupt.
_MAX_SKIP = 1 << 62


def _skip(f, nbytes: int, count: int) -> None:
    """Seek past ``nbytes`` of array data, or say why the count cannot be right.

    A corrupt count can ask for a seek no file object accepts: a local file raises
    ValueError past 2**63, and ``BytesIO`` raises OverflowError past its ssize_t, which
    is 2**31 under Pyodide. Either way the file is not GGUF, so say so.
    """
    if nbytes > _MAX_SKIP:
        raise GGUFError(f"implausible array length {count}")
    try:
        f.seek(nbytes, os.SEEK_CUR)
    except (ValueError, OverflowError):
        raise GGUFError(f"implausible array length {count}") from None


def _check_within(f) -> None:
    """Raise GGUFTruncated if a skip left the position past the end of the data.

    A seek past the end succeeds, and the next read finds the truncation. When the
    skipped array is the last thing in the header nothing reads after it, so check.
    """
    pos = f.tell()
    size = getattr(f, "size", None)  # RangeReader: from Content-Range, None if unknown
    if size is None and hasattr(f, "fileno") and hasattr(f, "seekable"):
        try:
            size = os.fstat(f.fileno()).st_size
        except (OSError, ValueError, AttributeError):
            size = None
    if size is None and hasattr(f, "getbuffer"):  # BytesIO, as the browser inspector uses
        with f.getbuffer() as buf:
            size = len(buf)
    if isinstance(size, int) and pos > size:
        raise GGUFTruncated("the file ends inside its own header (an incomplete "
                            "download?)")


# An array with one number per layer is kept if it is no longer than this.
_MAX_LAYERS = 4096


def _read_value(f, vtype: int, _depth: int = 0, keep: bool = False) -> Any:
    if vtype == _STRING:
        return _read_string(f)
    if vtype == _ARRAY:
        if _depth > 1:
            raise GGUFError("nested arrays too deep")
        (etype,) = struct.unpack("<I", _read(f, 4))
        (count,) = struct.unpack("<Q", _read(f, 8))
        # Token vocabularies are huge and useless to us: skip past them cheaply.
        if etype in _SCALAR_FMT:
            if keep and count <= _MAX_LAYERS:
                return [_read_scalar(f, etype) for _ in range(count)]
            _skip(f, struct.calcsize(_SCALAR_FMT[etype]) * count, count)
            return {"_array": True, "type": etype, "len": count, "skipped": True}
        for _ in range(count):
            _read_value(f, etype, _depth + 1)
        return {"_array": True, "type": etype, "len": count, "skipped": True}
    return _read_scalar(f, vtype)


def read_metadata(path: str, max_kv: int = 4096) -> Dict[str, Any]:
    """Return the raw GGUF key/value metadata block. Raises GGUFError on bad input."""
    with open(path, "rb") as f:
        kv, _ = _read_header(f, max_kv)
        return kv


def read_general(path: str) -> Dict[str, Any]:
    """The ``general.*`` keys a file starts with: its architecture and what kind it is.

    Reads a few hundred bytes. The vocabulary, which is most of a header and the slow part
    to parse, comes later and is not touched. Raises GGUFError on bad input.
    """
    with open(path, "rb") as f:
        return _read_header(f, only_general=True)[0]


def _read_header(f, max_kv: int = 4096, only_general: bool = False):
    """Read magic, counts and the key/value block. Leaves f at the tensor table.

    With ``only_general``, stop at the first key outside ``general.*`` instead.
    """
    head = f.read(24)
    if head[:4] != MAGIC:
        if not head:
            raise GGUFError("not a GGUF file: it is empty")
        raise GGUFError(_not_gguf_message(head))
    f.seek(-(len(head) - 4), os.SEEK_CUR)
    (version,) = struct.unpack("<I", _read(f, 4))
    if version == 1:
        raise GGUFError("GGUF version 1 (written before October 2023) is not supported; "
                        "re-convert the model with a current llama.cpp")
    if version not in (2, 3):
        raise GGUFError(f"unsupported GGUF version {version}. It may be newer than this "
                        "copy of llama-roofline: try `pip install -U llama-roofline`")
    (n_tensors,) = struct.unpack("<Q", _read(f, 8))
    (n_kv,) = struct.unpack("<Q", _read(f, 8))
    if n_kv > max_kv:
        raise GGUFError(f"implausible metadata count {n_kv}")
    kv: Dict[str, Any] = {"_gguf_version": version, "_n_tensors": n_tensors}
    for _ in range(n_kv):
        key = _read_string(f)
        if only_general and not key.startswith("general."):
            return kv, n_tensors
        (vtype,) = struct.unpack("<I", _read(f, 4))
        # The one array needed here: some models use more experts in some layers than in others.
        kv[key] = _read_value(f, vtype, keep=key.endswith(".expert_used_count"))
    _check_within(f)
    return kv, n_tensors


# --------------------------------------------------------------------------- tensors

# ggml type id -> (name, elements per block, bytes per block). A quantized tensor stores
# whole blocks, so its size is elements/block_size * type_size and not a bit count.
# Values follow the block structs in ggml-common.h; a type absent here makes the tensor
# unsized rather than mis-sized.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    # The Arm-repacked Q4_0 variants: the same 32-element, 18-byte blocks as Q4_0, stored
    # interleaved. llama.cpp stopped writing them in December 2024 but files remain.
    31: ("Q4_0_4_4", 32, 18), 32: ("Q4_0_4_8", 32, 18), 33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    # NVFP4: 64 elements as 4 sub-blocks of 16, four E4M3 scale bytes and 32 bytes of
    # packed 4-bit values. Q1_0 and Q2_0: one fp16 scale per block of 128 and 64.
    40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
    # One 8-bit float per element. PTQ1_0: 128 ternary values in 24 + 2 bytes and an fp16
    # scale. The ids between the two are not assigned.
    43: ("F8_E4M3", 1, 1), 143: ("PTQ1_0", 128, 28),
}

# Type ids that ggml has defined but whose block layout this table does not carry. They
# get a name, and stay unsized, so the report can say what it could not count.
GGML_TYPE_NAMES_UNSIZED = {36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8"}


def type_name(tid: int) -> str:
    """The ggml name of a type id, or ``type<N>`` for an id this table does not know."""
    info = GGML_TYPES.get(tid)
    if info:
        return info[0]
    return GGML_TYPE_NAMES_UNSIZED.get(tid, f"type{tid}")


def unsized_types(tensors: List[Dict[str, Any]]) -> List[str]:
    """Names of the types whose tensors could not be sized, most common first."""
    counts: Dict[str, int] = {}
    for t in tensors:
        if t["bytes"] is None:
            counts[t["type"]] = counts.get(t["type"], 0) + 1
    return [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])]


def read_tensors(path: str, max_tensors: int = 100000) -> List[Dict[str, Any]]:
    """The per-tensor type map: name, ggml type, shape and size in bytes.

    This is the part of a GGUF file that actually determines what it costs to run, and
    the part its filename does not describe. Two files carrying the same format label
    can hold different types per tensor depending on what they were quantized from.
    """
    with open(path, "rb") as f:
        return read_gguf(f, max_tensors=max_tensors)[1]


def read_gguf(f, max_kv: int = 4096, max_tensors: int = 100000):
    """Metadata and tensor table from any seekable binary file object.

    Only the header is read, never the weights, so the object can be a local file, a
    ``BytesIO`` holding the first few MB of one, or a reader over HTTP range requests.
    Returns ``(metadata, tensors)``.
    """
    kv, n_tensors = _read_header(f, max_kv)
    if n_tensors > max_tensors:
        raise GGUFError(f"implausible tensor count {n_tensors}")
    out: List[Dict[str, Any]] = []
    for _ in range(n_tensors):
        name = _read_string(f)
        (n_dims,) = struct.unpack("<I", _read(f, 4))
        if n_dims > 8:
            raise GGUFError(f"implausible tensor rank {n_dims}")
        dims = list(struct.unpack(f"<{n_dims}Q", _read(f, 8 * n_dims)))
        (tid,) = struct.unpack("<I", _read(f, 4))
        (offset,) = struct.unpack("<Q", _read(f, 8))
        elements = 1
        for d in dims:
            elements *= d
        info = GGML_TYPES.get(tid)
        nbytes = None
        if info and elements % info[1] == 0:
            nbytes = elements // info[1] * info[2]
        out.append({
            "name": name, "type_id": tid,
            "type": type_name(tid),
            "dims": dims, "elements": elements,
            "bytes": nbytes, "offset": offset,
        })
    # Tensor data starts at the next multiple of the alignment after the table.
    align = kv.get("general.alignment")
    align = align if isinstance(align, int) and align > 0 else 32
    kv["_alignment"] = align
    kv["_data_start"] = -(-f.tell() // align) * align
    return kv, out


def size_from_offsets(tensors: List[Dict[str, Any]], data_bytes: Optional[int],
                      alignment: int = 32) -> List[str]:
    """Size the tensors the type table cannot, from where the next tensor starts.

    Tensors are stored back to back, each padded to the alignment, so the distance from
    one tensor's offset to the next is its size plus under ``alignment`` bytes of
    padding. That makes a type llama.cpp added after this release countable, to within
    the padding, without knowing its block layout. The last tensor runs to the end of
    the data section, which needs ``data_bytes`` (file size minus the data start).

    Fills ``bytes`` in place, marks those tensors ``bytes_from_offsets``, and returns
    the names of the types it sized this way. A gap that is negative or that would
    disagree with a tensor of known size is left alone.
    """
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    estimated: Dict[str, int] = {}
    for pos, i in enumerate(order):
        t = tensors[i]
        if t["bytes"] is not None:
            continue
        if pos + 1 < len(order):
            end = tensors[order[pos + 1]]["offset"]
        elif data_bytes is not None:
            end = data_bytes
        else:
            continue
        gap = end - t["offset"]
        if gap <= 0:
            continue
        t["bytes"] = gap
        t["bytes_from_offsets"] = True
        estimated[t["type"]] = estimated.get(t["type"], 0) + 1
    return [k for k, _ in sorted(estimated.items(), key=lambda kv: -kv[1])]


# Tensors read once per token during generation: every repeating block, the final norm,
# and the output head. The token embedding is a row lookup, so only one row of it is
# touched per token, which is why file size overstates decode traffic.
_EMBED_NAMES = ("token_embd.weight",)

# A second embedding table, indexed by token like the first: Gemma 3n and the Gemma 4 E
# models keep a small vector per layer for every token in the vocabulary. llama.cpp fetches
# it with ggml_get_rows (build_inp_per_layer in src/models/gemma3n.cpp and gemma4.cpp), so
# one row is read per token. The other architectures that carry a tensor of this name
# (Qwen3.8 Flash Next is one) gather a few rows of it per token with the same call.
# It is never the output head, so unlike token_embd it is left out whether or not the
# model is tied. The projections that go with it (per_layer_model_proj, blk.N.inp_gate,
# blk.N.proj, altup_proj) are matrix multiplications, read in full, and stay counted.
_PER_LAYER_EMBED_NAMES = ("per_layer_token_embd.weight",)


def per_layer_embedding_bytes(tensors: List[Dict[str, Any]]) -> int:
    """Size of the per-layer token embedding table, 0 for a model without one.

    These bytes are in the file, and in the model size llama-bench reports, but decode
    only looks up rows in them.
    """
    return sum(t["bytes"] or 0 for t in tensors if t["name"] in _PER_LAYER_EMBED_NAMES)


# Learned absolute positions (GPT-2, StarCoder, MPT): one row per position in the context
# window, and ggml_get_rows fetches the row of the current one.
_POSITION_EMBED_NAMES = ("position_embd.weight",)

_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(nextn\.)?")


def nextn_bytes(tensors: List[Dict[str, Any]]) -> int:
    """Size of the multi-token-prediction (NextN) layers, 0 for a model without them.

    GLM 4.5, Qwen 3.5 and others ship one or more extra blocks after the last ordinary one,
    which guess the token after next for speculative decoding. llama.cpp leaves them on
    disk unless it is asked to load them (``load_mtp`` is false by default) and ordinary
    decode never runs them. Every such block holds a ``blk.N.nextn.*`` tensor, and the
    whole block is counted here. A file made only of these blocks is a draft model on its
    own: it reads all of them, so the answer is 0.
    """
    extra = _nextn_blocks(tensors)
    return sum(t["bytes"] or 0 for t in tensors if _block(t) in extra)


def _block(tensor: Dict[str, Any]) -> Optional[str]:
    m = _BLOCK_RE.match(tensor["name"])
    return m.group(1) if m else None


def _nextn_blocks(tensors: List[Dict[str, Any]]) -> Set[Optional[str]]:
    """The block numbers ``nextn_bytes`` counts."""
    blocks, extra = set(), set()
    for t in tensors:
        m = _BLOCK_RE.match(t["name"])
        if m:
            blocks.add(m.group(1))
            if m.group(2):
                extra.add(m.group(1))
    return set() if extra == blocks else extra


# The experts of a layer, as llama.cpp names them (src/llama-arch.cpp): one tensor per
# projection with the expert number as its last dimension. gate_up is gate and up in one.
# ggml_mul_mat_id multiplies by the slices of the experts a token is routed to and does not
# touch the others; biases and scales are fetched by expert number too. Shared experts
# (_shexp), the router (ffn_gate_inp) and exp_probs_b are read in full and do not match.
_EXPERTS_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|down|up|gate_up)_exps\."
                         r"(?:weight|bias|scale|itq\.post_output_scale)$")
# Older files, the first Mixtral ones among them, have a tensor for every expert.
_ONE_EXPERT_RE = re.compile(r"^(blk\.(\d+)\.ffn_(?:gate|down|up))\.(\d+)\.(?:weight|bias)$")
# kaiLLM files pack the experts of a layer one after the other, not all to the same size,
# and the tensor table does not say where each one starts.
_PACKED_EXPERTS_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|down|up|gate_up)_exps\.itq\.stream$")
# Named like experts and not split by expert, or a few KB: counted in full.
_BESIDE_EXPERTS_RE = re.compile(r"^blk\.\d+\.ffn_(?:norm_exps\.weight|"
                                r"\w+_exps\.itq\.(?:su|sv|wscale))$")
_EXPERT_LIKE_RE = re.compile(r"_(?:ch)?exps\.")


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def expert_reads(tensors: List[Dict[str, Any]],
                 kv: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """How much of its expert tensors a mixture-of-experts model reads for one token.

    Returns None for a model without experts. Otherwise ``bytes`` is the size of the routed
    expert tensors and ``bytes_read`` the part one token reads. Which experts that is changes
    from token to token. How many it is does not, and the experts of a tensor all have one
    size, so this is a count. Where they are packed to different sizes it is the average
    over the experts, and ``estimate`` is True.

    ``count`` is the number of experts and ``used`` how many a token uses in each layer, or
    ``[fewest, most]`` if the layers differ. When the header does not settle the matter,
    ``bytes_read`` is None and ``reason`` says why.

    Prediction layers are left out, as ``nextn_bytes`` already counts them whole.
    """
    arch = kv.get("general.architecture")
    prefix = f"{arch}." if isinstance(arch, str) else ""
    count, used = kv.get(prefix + "expert_count"), kv.get(prefix + "expert_used_count")
    named = [t for t in tensors
             if _EXPERT_LIKE_RE.search(t["name"]) or _ONE_EXPERT_RE.match(t["name"])]
    if not named and not (_positive(count) and count > 1):
        return None
    out: Dict[str, Any] = {"count": count if _positive(count) else None, "used": None,
                           "bytes": 0, "bytes_read": None, "estimate": False, "reason": None}

    def unknown(reason: str) -> Dict[str, Any]:
        out.update(reason=reason, bytes=None, estimate=False)
        return out

    if not _positive(count):
        return unknown(f"the header does not say how many experts there are "
                       f"({prefix}expert_count)")
    if not named:
        return unknown(f"the header says {count} experts, but no tensor holds them under a "
                       "name this version knows")
    if used is None:
        return unknown("the header does not say how many experts a token uses "
                       f"({prefix}expert_used_count)")

    left_out = _nextn_blocks(tensors)
    read = 0
    uses: Set[int] = set()
    separate: Dict[str, List[Dict[str, Any]]] = {}
    for t in named:
        name = t["name"]
        if _block(t) in left_out or _BESIDE_EXPERTS_RE.match(name):
            continue
        merged, packed = _EXPERTS_RE.match(name), _PACKED_EXPERTS_RE.match(name)
        one = _ONE_EXPERT_RE.match(name)
        m = merged or packed
        if one:
            layer = int(one.group(2))
            separate.setdefault(one.group(1) + name[one.end(3):], []).append(t)
        elif m:
            layer = int(m.group(1))
        else:
            return unknown(f"{name} is stored in a way this version does not know")
        if merged and t["dims"][-1:] != [count]:
            return unknown(f"the shape of {name} does not fit the {count} experts in the "
                           "header")
        if t["bytes"] is None:
            return unknown(f"the size of {name} is not known")
        here = used
        if isinstance(used, list):
            here = used[layer] if layer < len(used) else None
        if not _positive(here):
            return unknown(f"{prefix}expert_used_count has no usable number for layer {layer}")
        if here > count:
            return unknown(f"{prefix}expert_used_count is {here}, more than the {count} "
                           "experts there are")
        uses.add(here)
        out["estimate"] = out["estimate"] or bool(packed)
        out["bytes"] += t["bytes"]
        read += t["bytes"] * here // count
    for name, each in separate.items():
        if len(each) != count:
            return unknown(f"{name} has {len(each)} experts where the header says {count}")
        out["estimate"] = out["estimate"] or len({t["bytes"] for t in each}) > 1
    out["bytes_read"] = read
    if uses:
        out["used"] = min(uses) if len(uses) == 1 else [min(uses), max(uses)]
    return out


def streamed_bytes(tensors: List[Dict[str, Any]],
                   kv: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Bytes read per generated token, and how that splits.

    Returns None if any tensor could not be sized, because a partial total would be
    worse than no total.

    ``kv`` is the metadata from ``read_gguf``. A mixture-of-experts model needs it: only the
    experts a token is routed to are read, and the metadata says how many that is. The result
    for such a model has an ``experts`` key (see ``expert_reads``), and ``streamed_bytes`` in
    it is None if the number cannot be known.
    """
    if not tensors or any(t["bytes"] is None for t in tensors):
        return None
    total = sum(t["bytes"] for t in tensors)
    embed = sum(t["bytes"] for t in tensors if t["name"] in _EMBED_NAMES)
    head = sum(t["bytes"] for t in tensors if t["name"].startswith("output.weight"))
    tied = head == 0 and embed > 0
    # A tied model has no separate head: the embedding matrix is the output projection,
    # so it is streamed in full every token and must stay in the total.
    per_layer = per_layer_embedding_bytes(tensors)
    position = sum(t["bytes"] for t in tensors if t["name"] in _POSITION_EMBED_NAMES)
    nextn = nextn_bytes(tensors)
    streamed: Optional[int] = total - per_layer - position - nextn - (0 if tied else embed)
    experts = expert_reads(tensors, kv or {})
    if experts:
        experts["bytes_per_token_all_experts"] = streamed
        streamed = (None if experts["reason"]
                    else streamed - experts["bytes"] + experts["bytes_read"])
    out = {
        "total_bytes": total,
        "streamed_bytes": streamed,
        "embedding_bytes": embed,
        "per_layer_embedding_bytes": per_layer,
        "position_embedding_bytes": position,
        "nextn_bytes": nextn,
        "head_bytes": embed if tied else head,
        "tied_embedding": tied,
        "head_share_pct": (100.0 * (embed if tied else head) / streamed) if streamed else None,
        "n_tensors": len(tensors),
    }
    if experts:
        out["experts"] = experts
    return out


def type_map(tensors: List[Dict[str, Any]]) -> Dict[str, int]:
    """How many tensors of each ggml type, biggest contributor first."""
    counts: Dict[str, int] = {}
    for t in tensors:
        counts[t["type"]] = counts.get(t["type"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# Norms and biases are stored in full precision in every recipe. They are a rounding error
# by bytes and including them would drag the effective bit rate towards 32 for reasons that
# have nothing to do with the quantization.
_FULL_PRECISION = ("F32", "F16", "BF16", "F64")


def composition(tensors: List[Dict[str, Any]],
                label: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """How much of a file is actually the type its name claims.

    A GGUF format label names a recipe. The recipe substitutes a different type per tensor
    when a shape does not divide by the block size, and llama-quantize does that silently.
    At small model sizes the substitution can take over the file: a Qwen2.5-0.5B built as
    Q3_K_M contains no Q3_K tensors at all.

    Measured over the repeating layers, because that is where the substitution happens and
    where decode spends its bytes. Returns None if any tensor could not be sized.
    """
    repeating = [t for t in tensors
                 if t["name"].startswith("blk.") and t["type"] not in _FULL_PRECISION]
    if not repeating or any(t["bytes"] is None for t in repeating):
        return None

    total = sum(t["bytes"] for t in repeating)
    elements = sum(t["elements"] for t in repeating)
    by_type: Dict[str, int] = {}
    for t in repeating:
        by_type[t["type"]] = by_type.get(t["type"], 0) + t["bytes"]

    expected = None
    if label:
        label = label.upper()
        known = {name for name, _, _ in GGML_TYPES.values()}
        # Q4_K_M means Q4_K tensors, Q4_0 means Q4_0, IQ4_XS means IQ4_XS. Try the label
        # itself, then the label with its recipe suffix removed. A file can legitimately
        # contain none of the expected type, so resolve against the ggml type names rather
        # than against what happens to be in this file: otherwise Q2_K with no Q2_K
        # tensors reports its expected type as "Q2", which is not a type.
        for candidate in (label, label.rsplit("_", 1)[0]):
            if candidate in known:
                expected = candidate
                break
        if expected is None:
            expected = label

    on_label = by_type.get(expected, 0) if expected else None
    return {
        "expected_type": expected,
        "on_label_bytes": on_label,
        "on_label_pct": (100.0 * on_label / total) if on_label is not None and total else None,
        "repeating_bytes": total,
        "repeating_tensors": len(repeating),
        # What the file actually costs per weight, against what its name implies.
        "bits_per_weight": (8.0 * total / elements) if elements else None,
        "by_type_pct": {k: round(100.0 * v / total, 1)
                        for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])},
        "by_type_bytes": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
    }


def _quant_from_name(path: str) -> Optional[str]:
    m = _QUANT_RE.search(os.path.basename(path))
    return m.group(1).upper() if m else None


def _blank_description(path: str) -> Dict[str, Any]:
    return {
        "path": path,
        "name": os.path.splitext(os.path.basename(path))[0],
        "file_bytes": None,
        "arch": None,
        "quant": _quant_from_name(path),
        "n_params": None,
        "n_expert": None,
        "n_expert_used": None,
        "context_length": None,
        "is_moe": False,
        "metadata_ok": False,
        "metadata_error": None,
    }


def describe_metadata(kv: Dict[str, Any], path: str,
                      file_bytes: Optional[int] = None) -> Dict[str, Any]:
    """The same description as ``describe``, from a metadata block already read.

    ``path`` is used for the fallback name and quant label only, so it can be a URL.
    """
    info = _blank_description(path)
    info["file_bytes"] = file_bytes
    info["metadata_ok"] = True
    arch = kv.get("general.architecture")
    if isinstance(arch, str):
        info["arch"] = arch
    if isinstance(kv.get("general.name"), str):
        info["name"] = kv["general.name"]

    ftype = kv.get("general.file_type")
    if isinstance(ftype, int):
        info["quant"] = FTYPE_NAMES.get(ftype, f"ftype{ftype}")
    if isinstance(kv.get("general.size_label"), str):
        info["size_label"] = kv["general.size_label"]

    if arch:
        for key, dest in (
            (f"{arch}.expert_count", "n_expert"),
            (f"{arch}.expert_used_count", "n_expert_used"),
            (f"{arch}.context_length", "context_length"),
            (f"{arch}.block_count", "n_layer"),
            (f"{arch}.embedding_length", "n_embd"),
        ):
            val = kv.get(key)
            if isinstance(val, int):
                info[dest] = val

    info["is_moe"] = bool(info.get("n_expert"))
    return info


def describe(path: str) -> Dict[str, Any]:
    """Best-effort description of a GGUF file. Never raises.

    Keys: path, name, file_bytes, arch, quant, n_params, n_expert, n_expert_used,
    context_length, is_moe, metadata_ok, metadata_error.
    """
    info = _blank_description(os.path.abspath(path))
    try:
        info["file_bytes"] = os.path.getsize(path)
    except OSError as exc:
        info["metadata_error"] = str(exc)
        return info

    try:
        kv = read_metadata(path)
    except (GGUFError, OSError, struct.error) as exc:
        info["metadata_error"] = str(exc)
        return info

    out = describe_metadata(kv, path, info["file_bytes"])
    out["path"] = info["path"]
    return out
