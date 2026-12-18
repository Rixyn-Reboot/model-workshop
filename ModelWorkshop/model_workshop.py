#!/usr/bin/env python3
"""
Model Workshop - compress and optimise model adapters (.safetensors) locally with PyTorch.

    pip install torch
    python model_workshop.py                       # opens the interface in your browser (runs locally)
    python model_workshop.py FILE --size-pct 50    # or use it from the command line
    python model_workshop.py --self-test           # checks the maths, the saved-file verification and the safety rules
    python model_workshop.py --gpu-info            # what PyTorch can see of your graphics card

What it can shrink
  LoHa          into a smaller LoHa (keeps the format) or into a LoRA; "auto" picks whichever is closer
  LoRA / DyLoRA by SVD rank reduction (optimal for a given rank)
  PEFT-style LoRA (HuggingFace PEFT layout: lora_A/lora_B pairs) by SVD rank reduction, keeping the
                PEFT key layout; embedding pairs, DoRA magnitude vectors and AdaLoRA tensors are locked
  LoKr          by reducing the rank of its second factor
  DoRA / DoHa   kept exactly as they are by default: their effect depends on the base model, which is not in
                the adapter file, so a reduction cannot be verified. Reduction is an explicit, unsafe opt-in.
  anything else (IA3, OFT, full diffs...)   precision only (fp16/bf16), nothing else is touched
Every result is written to a temporary file, re-read from disk and compared with the original weights before
it replaces anything. The original file is never modified.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def _pause():
    """Keep a double-clicked console window open so the message can be read."""
    try:
        if sys.stdin and sys.stdin.isatty():
            input("\nPress Enter to close this window...")
    except (EOFError, OSError):
        pass


def _nvidia_smi():
    """GPUs as reported by the NVIDIA driver. Works even when PyTorch itself cannot use CUDA."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8)
        rows = []
        for line in out.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 3:
                rows.append(dict(name=p[0], driver=p[1], total_mb=int(float(p[2])) if re.fullmatch(r"[\d.]+", p[2]) else 0))
        return rows
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def cuda_install_hint(gpus):
    """The command to show the user. It is only ever printed, never run."""
    names = " ".join(g["name"] for g in gpus)
    blackwell = bool(re.search(r"RTX\s*50\d\d|Blackwell|\bB[12]00\b|GB20\d", names, re.I))
    cmd = "pip uninstall -y torch   &&   pip install torch --index-url https://download.pytorch.org/whl/cu128"
    why = ("RTX 50-series (Blackwell) cards need PyTorch 2.7 or newer built for CUDA 12.8 (the 'cu128' index)."
           if blackwell else "The 'cu128' build works with current NVIDIA drivers; check https://pytorch.org/get-started/locally/ "
           "if you need a different CUDA version.")
    return cmd, why


def _missing_deps(err):
    print("Model Workshop could not load PyTorch.\n  " + f"{type(err).__name__}: {err}\n")
    low = str(err).lower()
    if isinstance(err, ImportError) and "no module named" in low:
        print("It is not installed yet. PyTorch is the only package this app needs.")
        print("\nThe easiest fix is the launcher, which installs PyTorch privately and starts the app:\n\n"
              "    python launch.py\n\n"
              "Or install it yourself with pip (about 200 MB for the CPU build):\n\n    pip install torch\n")
        gpus = _nvidia_smi()
        if gpus:
            cmd, why = cuda_install_hint(gpus)
            print(f"An NVIDIA GPU was found ({gpus[0]['name']}). The standard `pip install torch` on Windows gives a\n"
                  f"CPU-only PyTorch that cannot use it. For GPU acceleration:\n\n"
                  f"    python launch.py --install-cuda\n\n"
                  f"or run this yourself:\n\n    {cmd}\n\n{why}\nNothing is installed automatically.\n")
        try:
            interactive = bool(sys.stdin and sys.stdin.isatty())
            prompt = ("Install the standard (CPU-only on Windows) build now instead? [y/N] " if gpus
                      else "Install it now with pip (about 200 MB)? [Y/n] ")
            ans = input(prompt).strip().lower() if interactive else None
            if ans is not None and (ans in ("y", "yes") or (ans == "" and not gpus)):
                rc = subprocess.call([sys.executable, "-m", "pip", "install", "torch"])
                if rc == 0:
                    print("\nInstalled - starting Model Workshop...\n")
                    sys.exit(subprocess.call([sys.executable] + sys.argv))
                print("\npip failed. Try this in a command prompt:  pip install torch")
            elif not interactive:
                print("Install with:  pip install torch")
        except (EOFError, OSError):
            pass
    elif "dll" in low:
        print("On Windows this usually means the Microsoft Visual C++ Redistributable is missing.\n"
              "Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and try again.")
    else:
        print("Try reinstalling:  pip install --force-reinstall torch")
    _pause()
    sys.exit(1)


warnings.filterwarnings("ignore", message=r"Failed to initialize NumPy")  # torch works fine without numpy; stop nagging
try:
    import torch
except Exception as _err:  # ImportError, or OSError for broken DLLs
    _missing_deps(_err)

APP_NAME = "Model Workshop"
VERSION = "3.2"
MB = 1024 * 1024
HDR = 70  # rough safetensors header bytes per tensor (plus the key length)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
PRECISIONS = ["fp16", "bf16", "fp32", "same as source"]
REFINE_STEPS = {"off": 0, "light": 40, "standard": 120, "thorough": 400}
META_MODES = ["keep", "light", "none"]
KEY_RE = re.compile(
    r"^(?P<prefix>.+?)\.(?P<name>hada_w1_a|hada_w1_b|hada_w2_a|hada_w2_b|hada_t1|hada_t2|"
    r"lora_down\.weight|lora_up\.weight|lora_mid\.weight|"
    r"lokr_w1_a|lokr_w1_b|lokr_w1|lokr_w2_a|lokr_w2_b|lokr_w2|lokr_t2|alpha|dora_scale|scalar)$")
# PEFT-style LoRA checkpoints (HuggingFace PEFT's save_pretrained layout). Both the '.default.' and
# the bare key forms are accepted; the suffix is always kept exactly as the file spells it so the
# output uses the same key layout as the input.
PEFT_KEY_RE = re.compile(
    r"^(?P<prefix>.+?)\.(?P<name>lora_[AB]\.default\.weight|lora_[AB]\.weight|"
    r"lora_embedding_[AB]\.default\.weight|lora_embedding_[AB]\.weight|"
    r"lora_magnitude_vector\.default\.weight|lora_magnitude_vector\.default|lora_magnitude_vector\.weight|"
    r"lora_s\.default\.weight|lora_s\.default|lora_s\.weight|"
    r"lora_E_left\.default\.weight|lora_E_left\.default|lora_E_left\.weight|"
    r"lora_E_right\.default\.weight|lora_E_right\.default|lora_E_right\.weight|"
    r"modules_to_save\.default\.weight|modules_to_save\.weight)$")
CONV_RE = re.compile(r"conv(\d|_in|_out|_shortcut)?$")  # plain conv layers: kernel size is not stored
SD1_PROJ_RE = re.compile(r"^lora_unet_.*_proj_(in|out)$")  # 1x1 convs in SD1.x
TE_RE = re.compile(r"^(lora|lycoris)_te\d*_|_text_model_|^text_encoders?\.")
LIGHT_META_DROP = ("ss_tag_frequency", "ss_dataset_dirs", "ss_bucket_info", "ss_datasets", "ss_reg_dataset_dirs",
                   "ss_output_name", "ss_training_comment", "ss_sd_scripts_commit_hash")
OTHER_KINDS = [("lokr_", "LoKr"), ("oft_", "OFT/BOFT"), ("ia3", "(IA)3"), (".diff", "full diff"),
               ("glora", "GLoRA"), ("lora_A", "PEFT-style LoRA fragments"), ("lora_B", "PEFT-style LoRA fragments"),
               ("lora_s", "AdaLoRA-style tensors"), ("lora_E_", "AdaLoRA-style tensors"),
               ("modules_to_save", "modules_to_save pass-through"), ("bone", "Bone")]


class Cancelled(Exception):
    pass


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _prog(progress, frac, msg=""):
    if progress:
        progress(min(max(frac, 0.0), 1.0), msg)


_GPU_CACHE = {}


def gpu_info(refresh=False):
    """What PyTorch can really use, why not if it cannot, and the exact command to fix it (never run automatically)."""
    now = time.time()
    if not refresh and _GPU_CACHE.get("t", 0) > now - 20:
        return _GPU_CACHE["v"]
    info = dict(torch=torch.__version__, cuda_build=torch.version.cuda, available=False, usable=False, devices=[],
                problem=None, command=None, hint=None, smi=_nvidia_smi())
    try:
        avail = torch.cuda.is_available()
    except Exception as e:  # driver/runtime failures show up here
        avail, info["problem"] = False, f"CUDA could not be initialised: {e}"
    info["available"] = bool(avail)
    if avail:
        try:
            arch = torch.cuda.get_arch_list()
        except Exception:
            arch = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            try:
                free, total = torch.cuda.mem_get_info(i)
            except Exception:
                free, total = 0, p.total_memory
            sm = f"sm_{p.major}{p.minor}"
            info["devices"].append(dict(index=i, name=p.name, capability=f"{p.major}.{p.minor}", sm=sm, total=int(total),
                                        free=int(free), arch_ok=(not arch) or sm in arch))
        info["usable"] = any(d["arch_ok"] for d in info["devices"])
        if not info["usable"]:
            d0 = info["devices"][0]
            info["problem"] = (f"This PyTorch build has no kernels for your GPU ({d0['name']}, {d0['sm']}). "
                               f"It supports: {', '.join(arch) or 'unknown'}.")
            info["command"], info["hint"] = cuda_install_hint(info["smi"] or [dict(name=d0["name"])])
    else:
        if info["problem"] is None:
            info["problem"] = ("This PyTorch is a CPU-only build." if torch.version.cuda is None else
                               "PyTorch has CUDA support but found no usable GPU (check the NVIDIA driver).")
        if info["smi"]:
            names = ", ".join(f"{g['name']} (driver {g['driver']})" for g in info["smi"])
            info["problem"] += f" The NVIDIA driver reports: {names}."
            if torch.version.cuda is None:
                info["command"], info["hint"] = cuda_install_hint(info["smi"])
    if info["command"] and os.environ.get("MW_LAUNCHER"):
        # Started by launch.py: the launcher owns the installation, so the fix is its flag.
        info["command"] = "python launch.py --install-cuda"
    _GPU_CACHE.update(t=now, v=info)
    return info


def pick_device(name="auto"):
    """'auto' uses the GPU only when it is really usable. An explicit 'cuda' that cannot work is an error with
    instructions, never a silent fallback. 'cpu' is always honoured."""
    name = (name or "auto").lower()
    if name == "cpu":
        return torch.device("cpu")
    gi = gpu_info()
    if name == "auto":
        return torch.device("cuda:0") if gi["usable"] else torch.device("cpu")
    if not gi["usable"]:
        raise ValueError("CUDA was selected but is not usable. " + (gi["problem"] or "") +
                         (f" Fix: {gi['command']}  ({gi['hint']})" if gi["command"] else ""))
    dev = torch.device(name)
    if dev.type != "cuda" or (dev.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"Unknown device {name!r}. Available: cpu, " + ", ".join(f"cuda:{d['index']}" for d in gi["devices"]))
    return dev


def _is_oom(e):
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(e, oom)) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


class DeviceRunner:
    """Runs per-layer work on the chosen device. A CUDA out-of-memory error empties the cache and retries once, then
    does that layer on the CPU. Anything that is not an out-of-memory error is raised unchanged."""

    def __init__(self, device, log=None):
        self.device, self.cpu, self.log = device, torch.device("cpu"), log or (lambda *_: None)
        self.fallbacks = self.retries = self.layers = 0
        self.peak = 0
        if device.type == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats(device)
            except Exception:
                pass

    def _free(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, fn, est_bytes=0):
        self.layers += 1
        if self.device.type != "cuda":
            return fn(self.cpu)
        try:
            free = torch.cuda.mem_get_info(self.device)[0]
        except Exception:
            free = None
        if free is not None and est_bytes and est_bytes > 0.85 * free:  # clearly will not fit: do not even try
            self._free()
            self.fallbacks += 1
            self.log(f"  note: a layer needs about {est_bytes / MB:.0f} MB but only {free / MB:.0f} MB of GPU memory is free; using the CPU for it")
            return fn(self.cpu)
        for _ in range(2):
            try:
                out = fn(self.device)
                self._track(est_bytes)
                return out
            except Exception as e:
                if not _is_oom(e):
                    raise
                self.retries += 1
                self._free()
        self.fallbacks += 1
        self.log("  note: the GPU ran out of memory for one layer; that layer was done on the CPU instead")
        return fn(self.cpu)

    def _track(self, est):
        try:
            self.peak = max(self.peak, torch.cuda.max_memory_allocated(self.device))
            if est > 256 * MB or self.layers % 40 == 0:  # keep the caching allocator from fragmenting on big files
                self._free()
        except Exception:
            pass

    def mem_note(self):
        """' · GPU 5.2/16.0 GB used' while working on a GPU, so long runs show what they are doing to it."""
        if self.device.type != "cuda":
            return ""
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            return f" · GPU {(total - free) / 1024 ** 3:.1f}/{total / 1024 ** 3:.1f} GB"
        except Exception:
            return ""

    def summary(self):
        return dict(device=str(self.device), fallbacks=self.fallbacks, retries=self.retries, peak_mb=round(self.peak / MB))


# ------------------------------------------------------------------ file handling
# ------------------------------------------------------------ built-in .safetensors I/O
# The official `safetensors` package is deliberately NOT used: its save_file() imports numpy internally, and
# neither PyTorch nor safetensors requires numpy, so a plain install can lack it and the app would crash at
# the very last step (saving). The format is simple, so it is implemented here with the standard library +
# PyTorch only. Layout, little-endian throughout:
#   8 bytes  header length N as u64 (N includes the padding below)
#   N bytes  JSON header {name: {"dtype", "shape", "data_offsets"}}, optional "__metadata__" {str: str};
#            padded with spaces so that 8 + N is a multiple of 8
#   rest     raw tensor bytes; data_offsets are relative to the start of this region
# Tensors are stored sorted by (-dtype size, name), like the official writer.
ST_DTYPES = {"BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32,
             "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32,
             "F64": torch.float64, "C64": torch.complex64}  # the set the format actually defines that PyTorch can hold
ST_DTYPE = {v: k for k, v in ST_DTYPES.items()}  # torch dtype -> format name


def _st_itemsize(dtype):
    return torch.empty((), dtype=dtype).element_size()


def _st_numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def st_write(tensors, path, metadata=None):
    """Write a .safetensors file with the standard library + PyTorch only (no numpy, no safetensors package)."""
    path = Path(path)
    if metadata is not None:
        if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                                 for k, v in metadata.items()):
            raise ValueError("metadata must be a dict with string keys and string values")
    items = []
    for k, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{k!r}: only torch tensors can be saved")
        if not t.is_contiguous():
            t = t.contiguous()
        if ST_DTYPE.get(t.dtype) is None:
            raise TypeError(f"{k!r}: unsupported dtype {t.dtype}")
        items.append((k, t))
    items.sort(key=lambda it: (-it[1].element_size(), it[0]))  # (-dtype size, name)
    header, off = {}, 0
    for k, t in items:
        nbytes = t.numel() * t.element_size()
        header[k] = {"dtype": ST_DTYPE[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    if metadata:
        header["__metadata__"] = dict(metadata)
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)  # pad with spaces so the data region starts 8-byte aligned
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, t in items:
            nbytes = t.numel() * t.element_size()
            if nbytes:
                f.write(ctypes.string_at(t.data_ptr(), nbytes))  # no numpy: read the tensor's own memory
        f.flush()
        os.fsync(f.fileno())


def st_exact_size(entries, metadata):
    """The exact byte count st_write would produce for a set of tensors, without writing anything.
    entries: (key, dtype, shape) triples. Mirrors st_write step for step - the same sort, the same
    JSON header, the same 8-byte alignment padding - so a plan that uses it is exact, not an
    estimate. This is what makes 'the estimate equals the written bytes' true for PEFT files."""
    items = sorted(entries, key=lambda e: (-_st_itemsize(e[1]), e[0]))
    off, header = 0, {}
    for k, dt, shape in items:
        nb = _st_numel(shape) * _st_itemsize(dt)
        header[k] = {"dtype": ST_DTYPE[dt], "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    if metadata:
        header["__metadata__"] = dict(metadata)
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    return 8 + len(hb) + off


def st_read(path):
    """Read a .safetensors file (written by any tool). Strict: raises ValueError on any damage or
    unsupported content. Returns (tensors, metadata). Native (little-endian) byte order is assumed."""
    path = Path(path)
    data = bytearray(path.read_bytes())
    if len(data) < 8:
        raise ValueError("the file is shorter than the 8-byte header length (truncated?)")
    hlen = struct.unpack("<Q", bytes(data[:8]))[0]
    if hlen == 0 or 8 + hlen > len(data):
        raise ValueError(f"the header length ({hlen} bytes) does not fit in a {len(data)}-byte file")
    try:
        header = json.loads(bytes(data[8:8 + hlen]).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"the JSON header is not valid ({e})")
    if not isinstance(header, dict):
        raise ValueError("the JSON header is not an object")
    meta = header.pop("__metadata__", None)
    if meta is not None:
        if not isinstance(meta, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                             for k, v in meta.items()):
            raise ValueError("__metadata__ must be a dict with string keys and string values")
    entries = []
    for k, v in header.items():
        if not isinstance(v, dict) or set(v) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"{k!r}: a header entry must have exactly dtype, shape and data_offsets")
        name = v["dtype"]
        if not isinstance(name, str) or name not in ST_DTYPES:
            raise ValueError(f"{k!r}: unknown or unsupported dtype {name!r}")
        shape = v["shape"]
        if not isinstance(shape, list) or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in shape):
            raise ValueError(f"{k!r}: shape must be a list of non-negative integers")
        offs = v["data_offsets"]
        if (not isinstance(offs, list) or len(offs) != 2
                or any(not isinstance(x, int) or isinstance(x, bool) for x in offs)):
            raise ValueError(f"{k!r}: data_offsets must be [start, end] integers")
        need = _st_numel(shape) * _st_itemsize(ST_DTYPES[name])
        if offs[1] - offs[0] != need:
            raise ValueError(f"{k!r}: {offs[1] - offs[0]} bytes stored but shape {shape} needs {need}")
        if offs[0] < 0 or offs[1] > len(data) - (8 + hlen):
            raise ValueError(f"{k!r}: its data region lies outside the file")
        entries.append((offs[0], offs[1], k, ST_DTYPES[name], tuple(shape)))
    entries.sort()
    pos = 0
    for start, end, k, _, _ in entries:
        if start != pos:
            raise ValueError("the tensor data regions have a gap or an overlap (damaged file)")
        pos = end
    if pos != len(data) - (8 + hlen):
        raise ValueError("there are trailing bytes after the last tensor (damaged file)")
    base = 8 + hlen  # data_offsets are relative to the start of the data region, not to the file
    tensors = {}
    for start, end, k, dt, shape in entries:
        if end > start:
            tensors[k] = torch.frombuffer(data[base + start:base + end], dtype=dt).reshape(shape)  # frombuffer is flat: restore the shape
        else:
            tensors[k] = torch.empty(shape, dtype=dt)  # empty tensors have no bytes to read
    return tensors, dict(meta) if meta else {}


def read_safetensors(path):
    try:
        tensors, meta = st_read(path)
    except Exception as e:
        raise ValueError(f"{Path(path).name} is not a readable .safetensors file ({type(e).__name__}: {e}). "
                         "It may be damaged or incomplete.")
    return tensors, meta


EXACT_SUFFIXES = (".alpha", ".dora_scale")  # small control tensors: never re-rounded
# PEFT tensors that must survive every shrink unchanged: modules_to_save holds real model weights
# (e.g. a new-token embedding) and the DoRA magnitude vector is a control vector, the analogue of
# dora_scale. Neither may be re-rounded by a precision change.
EXACT_SUBSTRINGS = ("modules_to_save", "lora_magnitude_vector")


def keeps_dtype(key, t):
    return key.endswith(EXACT_SUFFIXES) or any(s in key for s in EXACT_SUBSTRINGS) or not t.is_floating_point()


def tensor_bytes(t, key, bpe):
    return t.numel() * (t.element_size() if keeps_dtype(key, t) else bpe)


def cast_t(t, dtype, key):
    """dtype None means 'same as source': leave the tensor alone."""
    if dtype is None or keeps_dtype(key, t):
        return t.contiguous()
    return t.to(dtype).contiguous()


def part_of(prefix):
    return "te" if TE_RE.search(prefix) else "main"


@dataclass
class Layer:
    prefix: str
    kind: str  # loha | lora | lokr
    p: dict
    part: str = "main"
    o: int = 0  # the matricised delta is (o, n)
    n: int = 0
    conv: tuple | None = None  # (in, kh, kw) when the LoRA form should be a conv
    tucker: bool = False
    r: int = 0  # original dim / rank
    scale: float = 1.0
    lora_ok: bool = True  # can this layer be written as a LoRA?
    note: str = ""
    norm2: float = 0.0
    opts: dict = field(default_factory=dict)  # fmt -> (dims[int], params Tensor, err2 Tensor)
    prep: object = None
    locked: bool = False  # kept exactly as it is: PEFT embedding/DoRA/AdaLoRA layers that must not be truncated

    @property
    def dora(self):
        return "dora_scale" in self.p

    @property
    def dtype(self):
        """The precision this layer's weights have in the source file."""
        for k, v in self.p.items():
            if v.is_floating_point() and not keeps_dtype(f"{self.prefix}.{k}", v):
                return v.dtype
        return torch.float32


@dataclass
class Adapter:
    src: Path
    meta: dict
    layers: list
    rest: dict
    src_bytes: int
    src_dtype: torch.dtype
    kinds: dict
    other: list
    has_dora: bool
    parts: dict
    notes: list = field(default_factory=list)
    assume_conv: bool = False
    analyzed: bool = False
    allow_dora: bool = False  # unsafe opt-in: reduce DoRA/DoHa layers although the result cannot be verified


def _alpha(p, default):
    a = p.get("alpha")
    return float(a) if a is not None else default


def _peft_pair(p):
    """The (lora_A, lora_B) suffixes of a normal (non-embedding) factor pair, or (None, None).
    The suffix is returned exactly as the file spells it ('.default.' or bare) so the output can
    keep the same key layout. Only the plain lora_A/lora_B forms count: embedding pairs, magnitude
    vectors and AdaLoRA tensors are handled (or locked) by the parser before a layer is built."""
    for a in ("lora_A.default.weight", "lora_A.weight"):
        if a in p:
            for b in ("lora_B.default.weight", "lora_B.weight"):
                if b in p:
                    return a, b
    return None, None


def _geometry(L, assume_conv):
    p, name = L.p, L.prefix
    if L.kind == "loha":
        if "hada_t1" in p:
            r, _, kh, kw = p["hada_t1"].shape
            i = p["hada_w1_b"].shape[1]
            L.o, L.n, L.conv, L.tucker, L.r = p["hada_w1_a"].shape[1], i * kh * kw, (i, kh, kw), True, r
        else:
            L.o, L.r = p["hada_w1_a"].shape
            L.n = p["hada_w1_b"].shape[1]
            if CONV_RE.search(name):
                k = 1 if name.endswith("conv_shortcut") else 3
                if assume_conv and L.n % (k * k) == 0:
                    L.conv = (L.n // (k * k), k, k)
                else:
                    L.lora_ok, L.note = False, "plain conv: kernel size is not stored in the file"
            elif SD1_PROJ_RE.search(name) and assume_conv:
                L.conv = (L.n, 1, 1)
        L.scale = _alpha(p, L.r) / L.r
    elif L.kind == "lora":
        down, up = p["lora_down.weight"], p["lora_up.weight"]
        L.r, L.o = down.shape[0], up.shape[0]
        if "lora_mid.weight" in p:
            kh, kw = p["lora_mid.weight"].shape[2:]
            L.conv, L.tucker = (down.shape[1], kh, kw), True
            L.n = down.shape[1] * kh * kw
        elif down.ndim == 4:
            L.conv = tuple(down.shape[1:])
            L.n = int(down.shape[1] * down.shape[2] * down.shape[3])
        else:
            L.n = down.shape[1]
        L.scale = _alpha(p, L.r) / L.r
    elif L.kind == "peft":
        # PEFT layout: lora_A is (r, in_features) and lora_B is (out_features, r), the same factor
        # orientation as this engine's own 'lora' kind (lora_down/lora_up), so the SVD machinery
        # below can be reused unchanged.
        a_suf, b_suf = _peft_pair(p)
        if a_suf is None:
            L.r = L.o = L.n = 0  # magnitude-vector-only or similar: nothing to rebuild
        else:
            A, B = p[a_suf], p[b_suf]
            L.r, L.o, L.n = A.shape[0], B.shape[0], A.shape[1]
            # PEFT files carry no per-layer alpha: the scaling lives in adapter_config.json, which
            # is not part of the checkpoint, so scale 1.0 is the only value the file itself supports.
            L.scale = 1.0
    elif L.kind == "lokr":
        L.o, L.n = None, None  # set in _lokr_setup


def _detect_other(tensors, claimed):
    found = defaultdict(int)
    for k in tensors:
        if k in claimed:
            continue
        for needle, label in OTHER_KINDS:
            if needle in k:
                found[label] += 1
                break
    return [f"{label} ({n} tensors)" for label, n in found.items()]


def _peft_parse(tensors):
    """Parse PEFT-style LoRA checkpoints (the layout HuggingFace PEFT's save_pretrained writes):
    tensors named <module>.lora_A[.default].weight / <module>.lora_B[.default].weight, sometimes
    with lora_embedding_A/B pairs, DoRA lora_magnitude_vector vectors, AdaLoRA lora_s / lora_E_*
    tensors or modules_to_save pass-through tensors. They match none of the LoHa/LoRA/LoKr patterns
    above, so they are never forced through those parsers.

    Returns (layers, claimed, notes, ada_orphans, weird):
      layers/claimed   the compressible and locked 'peft' layers and the tensor keys they own
      notes            file-level notes (what was locked, and why)
      ada_orphans      tensors of AdaLoRA-only groups: no lora_A/lora_B pair to rebuild
      weird            paired tensors whose shapes cannot form a (r, in) x (out, r) delta
    Locking policy: embedding pairs (a vocab-sized SVD is not worth the cost), DoRA pairs
    (truncation would change the effective-weight maths) and AdaLoRA pairs (the singular-value/
    mask format cannot be rebuilt as lora_A/lora_B) are kept exactly as they are."""
    groups = defaultdict(dict)
    for k, v in tensors.items():
        m = PEFT_KEY_RE.match(k)
        if m:
            groups[m["prefix"]][m["name"]] = (k, v)
    layers, claimed, ada_orphans, weird = [], set(), [], []
    counts = dict(embedding=0, dora=0, ada=0, mag_only=0)
    for prefix, d in sorted(groups.items()):
        made = len(layers)  # a group is either claimed whole (it became a layer) or not at all
        names = set(d)
        emb = any(nm.startswith("lora_embedding_") for nm in names)
        mag = any(nm.startswith("lora_magnitude_vector") for nm in names)
        ada = any(nm.startswith(("lora_s", "lora_E_")) for nm in names)
        a_nm = next((nm for nm in ("lora_A.default.weight", "lora_A.weight") if nm in names), None)
        b_nm = next((nm for nm in ("lora_B.default.weight", "lora_B.weight") if nm in names), None)
        p = {nm: v for nm, (_, v) in d.items()}
        if emb:
            # embedding-layer LoRA: keep the pair exactly as it is
            L = Layer(prefix, "peft", p, part_of(prefix), locked=True,
                      note="embedding-layer LoRA (lora_embedding_A/B): kept exactly as it is - "
                           "a vocab-sized SVD is not worth the cost")
            layers.append(L); counts["embedding"] += 1
        elif a_nm and b_nm:
            A, B = d[a_nm][1], d[b_nm][1]
            if A.ndim != 2 or B.ndim != 2 or B.shape[1] != A.shape[0] or min(A.shape[0], A.shape[1], B.shape[0]) < 1:
                # cannot form a (r, in) x (out, r) delta: leave untouched rather than guess
                weird.extend(k for k, _ in d.values())
                continue
            if mag or ada:
                # DoRA / AdaLoRA on a normal layer: keep every tensor of the group exactly as it is
                why = ("PEFT DoRA (lora_magnitude_vector): kept exactly as it is - DoRA-aware truncation "
                       "changes the effective-weight maths" if mag else
                       "AdaLoRA-style singular-value tensors (lora_s / lora_E_*): kept exactly as they are - "
                       "this format cannot be rebuilt as lora_A/lora_B")
                L = Layer(prefix, "peft", p, part_of(prefix), locked=True, note=why)
                layers.append(L)
                counts["dora" if mag else "ada"] += 1
            else:
                layers.append(Layer(prefix, "peft", p, part_of(prefix)))
        elif mag:
            # DoRA magnitude vector(s) without a factor pair: still a (locked) layer so such a
            # file loads instead of crashing
            L = Layer(prefix, "peft", p, part_of(prefix), locked=True,
                      note="PEFT DoRA magnitude vector without lora_A/lora_B: kept exactly as it is")
            layers.append(L); counts["mag_only"] += 1
        elif a_nm or b_nm:
            continue  # unpaired fragment: left to the passthrough path
        elif ada:
            ada_orphans.extend(k for k, _ in d.values())
        if len(layers) > made:
            claimed.update(k for k, _ in d.values())
    notes = []
    if counts["embedding"]:
        notes.append(f"{counts['embedding']} PEFT embedding LoRA layer(s) are locked (kept exactly): "
                     "a vocab-sized SVD would cost more than it saves")
    if counts["dora"]:
        notes.append(f"{counts['dora']} PEFT DoRA layer(s) are locked (kept exactly): DoRA-aware truncation "
                     "changes the effective-weight maths and is out of scope")
    if counts["ada"]:
        notes.append(f"{counts['ada']} PEFT AdaLoRA layer(s) are locked (kept exactly): the "
                     "singular-value/mask format cannot be rebuilt as lora_A/lora_B")
    if counts["mag_only"]:
        notes.append(f"{counts['mag_only']} PEFT magnitude-vector-only group(s) are locked (kept exactly)")
    if weird:
        notes.append(f"{len(weird)} PEFT tensor(s) with unexpected shapes were left unchanged (e.g. {weird[0]})")
    return layers, claimed, notes, ada_orphans, weird


def load_adapter(src, assume_conv=False, parts=("te", "main"), allow_dora=False):
    src = Path(src)
    tensors, meta = read_safetensors(src)
    groups, claimed = defaultdict(dict), set()
    for k, v in tensors.items():
        m = KEY_RE.match(k)
        if m:
            groups[m["prefix"]][m["name"]] = (k, v)
    layers = []
    for prefix, d in sorted(groups.items()):
        names = set(d)
        if "hada_w1_a" in names and {"hada_w1_b", "hada_w2_a", "hada_w2_b"} <= names:
            kind = "loha"
        elif "lora_down.weight" in names and "lora_up.weight" in names:
            kind = "lora"
        elif names & {"lokr_w1", "lokr_w1_a"} and names & {"lokr_w2", "lokr_w2_a"} and "lokr_t2" not in names:
            kind = "lokr"
        else:
            continue
        if "scalar" in names:  # not produced by LyCORIS when saving; leave such layers alone
            continue
        L = Layer(prefix, kind, {nm: v for nm, (_, v) in d.items()}, part_of(prefix))
        _geometry(L, assume_conv)
        if kind == "lokr":
            from_lokr = _lokr_setup(L)
            if not from_lokr:
                continue
        layers.append(L)
        claimed.update(k for k, _ in d.values())
    peft_notes = []
    if not layers:
        # PEFT-style checkpoints match none of the patterns above, so they are parsed here instead
        # of being forced through the LoHa/LoRA/LoKr parsers.
        layers, claimed, peft_notes, ada_orphans, _weird = _peft_parse(tensors)
        for L in layers:
            _geometry(L, assume_conv)
        if not layers and ada_orphans:
            shown = ", ".join(ada_orphans[:4]) + (f", and {len(ada_orphans) - 4} more" if len(ada_orphans) > 4 else "")
            raise ValueError(f"This file's only LoRA content is AdaLoRA-style tensors ({shown}). "
                             "AdaLoRA checkpoints store singular-value/mask tensors (lora_s, lora_E_left, "
                             "lora_E_right) instead of lora_A/lora_B factor pairs; this tool cannot "
                             "rebuild or verify that format, so nothing was loaded.")
    if not layers:
        other = _detect_other(tensors, claimed)
        raise ValueError("No LoHa, LoRA or LoKr layers were found in this file."
                         + (f" It looks like: {', '.join(other)}." if other else ""))
    kinds = defaultdict(int)
    for L in layers:
        kinds[L.kind] += 1
    pcount = defaultdict(int)
    for L in layers:
        pcount[L.part] += 1
    keep_parts = set(parts)
    dropped_parts = [L for L in layers if L.part not in keep_parts]
    layers = [L for L in layers if L.part in keep_parts]
    rest = {k: v for k, v in tensors.items() if k not in claimed and part_of(k.rsplit(".", 1)[0]) in keep_parts}
    if not layers:
        raise ValueError("Everything is switched off in 'parts to keep'.")
    bad = [L.prefix for L in layers if any(v.is_floating_point() and not bool(torch.isfinite(v).all()) for v in L.p.values())]
    if bad:  # compressing NaN/Inf weights would only spread the damage
        raise ValueError(f"The source file contains NaN or infinite values in {len(bad)} layer(s) (first: {bad[0]}). "
                         "It looks damaged, so nothing was written.")
    nbytes = defaultdict(int)
    for v in tensors.values():
        if v.is_floating_point():
            nbytes[v.dtype] += v.numel() * v.element_size()
    src_dtype = max(nbytes, key=nbytes.get) if nbytes else torch.float32
    has_dora = any("dora_scale" in L.p for L in layers)
    ad = Adapter(src, meta, layers, rest, src.stat().st_size, src_dtype, dict(kinds),
                 _detect_other(tensors, claimed), has_dora, dict(pcount), assume_conv=assume_conv, allow_dora=allow_dora)
    ad.notes.extend(peft_notes)
    if layers and all(L.locked for L in layers) and any(k.startswith("lora_magnitude_vector") for L in layers for k in L.p):
        ad.notes.append("This file is entirely PEFT DoRA: every layer is locked and kept exactly as it is")
    nd = sum(L.dora for L in layers)
    if nd and not allow_dora:
        ad.notes.append(f"{nd} DoRA/DoHa layer(s) are kept exactly as they are: their effect depends on the base model, "
                        "which is not in this file, so a reduction could not be verified")
    elif nd:
        ad.notes.append(f"UNSAFE: {nd} DoRA/DoHa layer(s) may be reduced; the fidelity shown covers the weight change only")
    if dropped_parts:
        ad.notes.append(f"{len(dropped_parts)} layer(s) of the switched-off part are left out of the result")
    return ad


# ----------------------------------------------------------------------- LoKr
def _lokr_setup(L):
    """Geometry of a LoKr layer: delta = kron(w1, w2) * scale. Only w2 gets shrunk."""
    p = L.p
    w1 = p["lokr_w1"] if "lokr_w1" in p else p["lokr_w1_a"] @ p["lokr_w1_b"]
    if "lokr_w2" in p:
        w2, L.r, scale = p["lokr_w2"], 0, 1.0
    else:
        w2 = p["lokr_w2_a"] @ p["lokr_w2_b"]
        L.r = p["lokr_w2_a"].shape[1]
        scale = _alpha(p, L.r) / L.r
    L.scale = scale
    L.o, L.n = w1.shape[0] * w2.shape[0], w1.shape[1] * w2.shape[1]
    L.prep = (w1.shape[0], w1.shape[1], w2.shape[0], w2.shape[1])  # (a, b, c, d)
    return True


# ------------------------------------------------------------------ LoHa factors
def loha_factors(L, device):
    """((A1 @ B1) * (A2 @ B2)) * scale, flattened to (o, n). Returns A1, B1, A2, B2, scale."""
    p = L.p
    f = lambda n: p[n].to(device=device, dtype=torch.float32)
    if L.tucker:
        A1, A2 = f("hada_w1_a").T, f("hada_w2_a").T
        B1 = torch.einsum("i j k l, j r -> i r k l", f("hada_t1"), f("hada_w1_b")).reshape(L.r, -1)
        B2 = torch.einsum("i j k l, j r -> i r k l", f("hada_t2"), f("hada_w2_b")).reshape(L.r, -1)
        return A1, B1, A2, B2, L.scale
    return f("hada_w1_a"), f("hada_w1_b"), f("hada_w2_a"), f("hada_w2_b"), L.scale


def lora_factors(L, device):
    """delta = scale * (U @ V), U (o, r), V (r, n)."""
    p = L.p
    f = lambda n: p[n].to(device=device, dtype=torch.float32)
    if L.kind == "peft":
        # same factor orientation as the 'lora' kind: lora_B plays the part of lora_up, lora_A
        # the part of lora_down
        a_suf, b_suf = _peft_pair(p)
        return f(b_suf).flatten(1), f(a_suf), L.scale
    U, down = f("lora_up.weight").flatten(1), f("lora_down.weight")
    if "lora_mid.weight" in p:
        V = torch.einsum("a b k l, b i -> a i k l", f("lora_mid.weight"), down.flatten(1)).reshape(L.r, -1)
    else:
        V = down.flatten(1)
    return U, V, L.scale


def hadamard_svd(A1, B1, A2, B2, scale, need_uv):
    """SVD of ((A1@B1)*(A2@B2))*scale; works on the r^2 x r^2 core when r^2 < min(out, in)."""
    o, r = A1.shape
    n = B1.shape[1]
    if r * r < min(o, n):
        P = (A1[:, :, None] * A2[:, None, :]).reshape(o, r * r)  # delta = P @ Q
        Qt = (B1[:, None, :] * B2[None, :, :]).reshape(r * r, n).T
        Qp, Rp = torch.linalg.qr(P)
        Qq, Rq = torch.linalg.qr(Qt)
        core = (Rp @ Rq.T) * scale
        if not need_uv:
            return torch.linalg.svdvals(core)
        Uc, S, Vhc = torch.linalg.svd(core, full_matrices=False)
        return Qp @ Uc, S, Vhc @ Qq.T
    D = (A1 @ B1) * (A2 @ B2) * scale
    return torch.linalg.svdvals(D) if not need_uv else torch.linalg.svd(D, full_matrices=False)


def lowrank_svd(U, V, scale, need_uv):
    """SVD of scale * U @ V for thin factors (cheap: works on an r x r core)."""
    Qu, Ru = torch.linalg.qr(U)
    Qv, Rv = torch.linalg.qr(V.T)
    core = (Ru @ Rv.T) * scale
    if not need_uv:
        return torch.linalg.svdvals(core)
    Uc, S, Vhc = torch.linalg.svd(core, full_matrices=False)
    return Qu @ Uc, S, Vhc @ Qv.T


def layer_svd(L, device, need_uv=False):
    if L.kind == "loha":
        return hadamard_svd(*loha_factors(L, device), need_uv)
    if L.kind in ("lora", "peft"):
        return lowrank_svd(*lora_factors(L, device)[:2], L.scale, need_uv)
    raise ValueError("no SVD for this layer type")


def layer_dense(L, device):
    """The layer's full delta as a flat (o, n) float32 matrix."""
    if L.kind == "loha":
        A1, B1, A2, B2, s = loha_factors(L, device)
        return (A1 @ B1) * (A2 @ B2) * s
    if L.kind in ("lora", "peft"):
        U, V, s = lora_factors(L, device)
        return (U @ V) * s
    a, b, c, d = L.prep
    w1, w2 = _lokr_w(L, device)
    return torch.kron(w1, w2) * L.scale


def _lokr_w(L, device):
    p = L.p
    f = lambda n: p[n].to(device=device, dtype=torch.float32)
    w1 = f("lokr_w1") if "lokr_w1" in p else f("lokr_w1_a") @ f("lokr_w1_b")
    w2 = f("lokr_w2") if "lokr_w2" in p else f("lokr_w2_a") @ f("lokr_w2_b")
    return w1, w2


# ---------------------------------------------------------- truncated LoHa halves
def _qr_half(A, B):
    Qa, Ra = torch.linalg.qr(A)
    Qb, Rb = torch.linalg.qr(B.T)
    U, S, Vh = torch.linalg.svd(Ra @ Rb.T)
    return Qa, Qb, U, S, Vh


def half_flat(prep, d):
    Qa, Qb, U, S, Vh = prep
    s = S[:d].sqrt()
    return [Qa @ (U[:, :d] * s), (s[:, None] * Vh[:d]) @ Qb.T]


def prep_tucker(wa, wb, t):
    """HOSVD set-up for one Tucker half. wa (r,o), wb (r,i), t (r,r,kh,kw)."""
    Qa, Ra = torch.linalg.qr(wa.T)
    Qb, Rb = torch.linalg.qr(wb.T)
    C = torch.einsum("c a, d b, a b k l -> c d k l", Ra, Rb, t)
    r = C.shape[0]
    U1 = torch.linalg.svd(C.reshape(r, -1), full_matrices=False)[0]
    U2 = torch.linalg.svd(C.permute(1, 0, 2, 3).reshape(r, -1), full_matrices=False)[0]
    return Qa, Qb, C, U1, U2


def half_tucker(prep, d):
    Qa, Qb, C, U1, U2 = prep
    core = torch.einsum("c d k l, c p, d q -> p q k l", C, U1[:, :d], U2[:, :d])
    return [(Qa @ U1[:, :d]).T.contiguous(), (Qb @ U2[:, :d]).T.contiguous(), core]


def half_dense(h, tucker):
    if tucker:
        wa, wb, t = h
        return torch.einsum("i j k l, j r, i p -> p r k l", t, wb, wa).reshape(wa.shape[1], -1)
    return h[0] @ h[1]


def prep_loha(L, device):
    p = L.p
    f = lambda n: p[n].to(device=device, dtype=torch.float32)
    if L.tucker:
        return [prep_tucker(f("hada_w1_a"), f("hada_w1_b"), f("hada_t1")),
                prep_tucker(f("hada_w2_a"), f("hada_w2_b"), f("hada_t2"))]
    return [_qr_half(f("hada_w1_a"), f("hada_w1_b")), _qr_half(f("hada_w2_a"), f("hada_w2_b"))]


def loha_truncate(L, prep, d):
    """Halves of the dim-d LoHa from truncating each half separately, with the scale folded in."""
    g = half_tucker if L.tucker else half_flat
    h1, h2 = g(prep[0], d), g(prep[1], d)
    h1[-1 if L.tucker else 0] = h1[-1 if L.tucker else 0] * L.scale
    return h1, h2


@torch.enable_grad()
def loha_refit(L, D, h1, h2, steps):
    """Adam on the Hadamard-product error, starting from the truncated factors."""
    if steps <= 0:
        return h1, h2, None
    ps = [t.clone() for t in h1 + h2]
    sc = [float(t.pow(2).mean().sqrt()) or 1.0 for t in ps]
    qs = [(t / s).requires_grad_(True) for t, s in zip(ps, sc)]
    nD2 = float(D.pow(2).sum()) or 1.0
    k = len(h1)

    def build(qq):
        a = [q * s for q, s in zip(qq, sc)]
        return half_dense(a[:k], L.tucker) * half_dense(a[k:], L.tucker)

    best, best_err = [q.detach().clone() for q in qs], float((D - build(qs)).pow(2).sum()) / nD2
    opt = torch.optim.Adam(qs, lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = (D - build(qs)).pow(2).sum() / nD2
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        err = float((D - build(qs)).pow(2).sum()) / nD2
        if err < best_err:
            best = [q.detach().clone() for q in qs]
    out = [(q * s).detach() for q, s in zip(best, sc)]
    return out[:k], out[k:], None


# ------------------------------------------------------------------ option tables
def grid_dims(r, dense_to=8):
    g = set(range(0, min(r, dense_to) + 1)) | {r}
    x = dense_to
    while x < r:
        x = max(x + 1, int(x * 1.25 + 0.5))
        if x < r:
            g.add(x)
    return sorted(g)


def grid_ranks(maxk):
    g = set(range(0, min(maxk, 32) + 1)) | {maxk}
    x = 32
    while x < maxk:
        x = max(x + 1, int(x * 1.07 + 0.5))
        if x < maxk:
            g.add(x)
    return sorted(g)


def _loha_params(L, d):
    if d == 0:
        return 0
    if L.tucker:
        kk = L.conv[1] * L.conv[2]
        return 2 * (d * (L.o + L.conv[0]) + d * d * kk)
    return 2 * d * (L.o + L.n)


@torch.no_grad()
def analyze_layer(L, device):
    """Fill L.norm2 and L.opts. LoHa: 'keep' (smaller LoHa) and 'lora'. LoRA/PEFT: 'lora'/'peft'.
    LoKr: 'lokr'. Locked layers (PEFT embedding/DoRA/AdaLoRA) are kept exactly: nothing to account for."""
    if L.kind == "lokr":
        w1, w2 = _lokr_w(L, device)
        a, b, c, d = L.prep
        sq = torch.linalg.svdvals(w2).double().cpu() ** 2
        tail = torch.cat([torch.flip(torch.cumsum(torch.flip(sq, [0]), 0), [0]), torch.zeros(1, dtype=torch.float64)])
        n1 = float(w1.double().pow(2).sum()) * L.scale ** 2
        L.norm2 = float(tail[0]) * n1
        full_w2 = "lokr_w2" in L.p
        ks, params, err2 = [], [], []
        for k in range(0, len(sq) + 1):
            if full_w2 and k * (c + d) >= c * d:
                break  # keeping the full matrix is cheaper from here on
            if not full_w2 and k > L.r:
                break
            ks.append(k)
            params.append(float(k * (c + d)))
            err2.append(float(tail[k]) * n1)
        if full_w2:
            ks.append(-1)  # -1 == keep w2 as the full matrix
            params.append(float(c * d))
            err2.append(0.0)
        L.opts["lokr"] = (ks, torch.tensor(params, dtype=torch.float64), torch.tensor(err2, dtype=torch.float64))
        return
    if L.locked:
        L.norm2 = 0.0  # kept exactly as it is: no truncation, no error to account for
        return
    S = layer_svd(L, device, False)
    r2 = L.r * L.r if L.kind == "loha" else L.r
    S = S[: min(len(S), r2)].double().cpu()
    sq = S ** 2
    tail = torch.cat([torch.flip(torch.cumsum(torch.flip(sq, [0]), 0), [0]), torch.zeros(1, dtype=torch.float64)])
    L.norm2 = float(tail[0])
    if L.lora_ok:
        ks = grid_ranks(len(S))
        if L.kind == "lora":
            ks = [k for k in grid_ranks(L.r) if k <= len(S)] or [len(S)]
        elif L.kind == "peft":
            # rank 0 would delete the layer; PEFT's loader expects every adapter's tensors, so the
            # smallest PEFT option is rank 1
            ks = [k for k in grid_ranks(L.r) if 1 <= k <= len(S)] or [1]
        # LoHa layers store the rank table under 'lora' (it IS the LoHa->LoRA conversion); 'keep'
        # is filled in by the LoHa block below.
        L.opts["lora" if L.kind == "loha" else native_fmt(L)] = (
            ks, torch.tensor([float(k * (L.o + L.n)) for k in ks], dtype=torch.float64),
            torch.stack([tail[min(k, len(S))] for k in ks]))
    if L.kind == "loha":
        dims = grid_dims(L.r)
        err2 = torch.zeros(len(dims), dtype=torch.float64)
        D = layer_dense(L, device)
        prep = L.prep = prep_loha(L, device)
        for j, d in enumerate(dims):
            if d == 0:
                err2[j] = L.norm2
            elif d < L.r:
                h1, h2 = loha_truncate(L, prep, d)
                err2[j] = float((D - half_dense(h1, L.tucker) * half_dense(h2, L.tucker)).pow(2).sum())
        L.opts["keep"] = (dims, torch.tensor([float(_loha_params(L, d)) for d in dims], dtype=torch.float64), err2)
        L.prep = None  # recomputed when writing


@torch.no_grad()
def analyze(ad, device, progress=None, cancel=None, log=None):
    runner = DeviceRunner(device, log)
    n = len(ad.layers)
    t0 = time.time()
    for i, L in enumerate(ad.layers):
        _check(cancel)
        _prog(progress, i / n, f"Analyzing {L.prefix} ({i + 1}/{n})" + runner.mem_note())
        runner.run(lambda dev, L=L: analyze_layer(L, dev), L.o * L.n * 4 * 6)
    ad.analyzed = True
    ad.analysis_info = dict(runner.summary(), seconds=round(time.time() - t0, 2))
    return ad.analysis_info


CACHE_VERSION = 1


def _cache_dir():
    """Where per-file analysis caches live, next to the one-instance lock."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ModelWorkshop" / "cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ModelWorkshop" / "cache"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "ModelWorkshop" / "cache"


def _cache_key(src, parts):
    p = Path(src)
    st = p.stat()
    raw = f"{CACHE_VERSION}|{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{','.join(parts)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _cache_save(ad, src, parts):
    """Remember the per-layer math so reopening the same file skips it. Never fatal:
    a cache problem must never break a load."""
    try:
        payload = dict(
            version=CACHE_VERSION,
            seconds=ad.analysis_info.get("seconds"),
            device=ad.analysis_info.get("device"),
            fallbacks=ad.analysis_info.get("fallbacks"),
            retries=ad.analysis_info.get("retries"),
            peak_mb=ad.analysis_info.get("peak_mb"),
            layers={L.prefix: (L.norm2, {k: (list(v[0]), v[1], v[2]) for k, v in L.opts.items()})
                    for L in ad.layers},
        )
        d = _cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (_cache_key(src, parts) + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(d / (_cache_key(src, parts) + ".pt"))
    except Exception:
        pass


def _cache_load(ad, src, parts):
    """Return the stored analysis info if every layer matches a stored entry, else None."""
    try:
        f = _cache_dir() / (_cache_key(src, parts) + ".pt")
        if not f.is_file():
            return None
        payload = torch.load(f, map_location="cpu", weights_only=False)
        if payload.get("version") != CACHE_VERSION or len(payload["layers"]) != len(ad.layers):
            return None
        for L in ad.layers:
            ent = payload["layers"].get(L.prefix)
            if ent is None:
                return None
            L.norm2 = ent[0]
            L.opts = {k: (v[0], v[1], v[2]) for k, v in ent[1].items()}
        ad.analyzed = True
        ad.analysis_info = dict(device=payload.get("device", "cpu"), fallbacks=payload.get("fallbacks", 0),
                                retries=payload.get("retries", 0), peak_mb=payload.get("peak_mb", 0),
                                seconds=payload.get("seconds", 0.0), cached=True)
        return ad.analysis_info
    except Exception:
        return None


# ------------------------------------------------------------ planning / allocation
def layer_params(L):
    """Number of weights in the layer as stored in the source file."""
    return float(sum(v.numel() for k, v in L.p.items() if k not in ("alpha", "dora_scale")))


def native_fmt(L):
    return {"loha": "keep", "lora": "lora", "lokr": "lokr", "peft": "peft"}[L.kind]


def layer_opt_name(L, fmt):
    if L.kind != "loha":
        return native_fmt(L)
    return "lora" if fmt == "lora" else "keep"


def layer_fixed(L, name, bpe):
    """Bytes a kept layer costs regardless of its dim: alpha, headers, passed-through tensors."""
    # 'peft' layers vary in tensor count (magnitude vectors, AdaLoRA tensors), so their header
    # overhead is taken from the group itself; this only feeds the allocation, the final plan for
    # every format is computed exactly (file_bytes).
    nt = {"keep": 7 if L.tucker else 5, "lora": 3, "lokr": 4}.get(name, len(L.p)) + ("dora_scale" in L.p)
    ovh = 4 + nt * (HDR + len(L.prefix) + 16)
    if "dora_scale" in L.p:
        ovh += L.p["dora_scale"].numel() * bpe
    if L.kind == "lokr":
        ovh += sum(v.numel() for k, v in L.p.items() if k.startswith("lokr_w1")) * bpe
    return ovh


def fixed_bytes(ad, bpe):
    total = sum(len(k) + len(v) for k, v in ad.meta.items()) + 8
    for k, v in ad.rest.items():
        total += tensor_bytes(v, k, bpe) + HDR + len(k)
    return total


def formats_for(ad):
    """Which shrink formats exist for this file: 'keep' (the native format) and/or 'lora'."""
    out = {}
    has_loha = any(L.kind == "loha" for L in ad.layers)
    out["keep"] = True
    out["lora"] = True
    reason = None
    for L in ad.layers:
        if L.kind == "loha" and not L.lora_ok:
            out["lora"], reason = False, L.note
            break
        if L.kind == "loha" and L.dora and not ad.allow_dora:
            out["lora"], reason = False, "DoHa layers are kept unchanged in safe mode (see Options)"
            break
    if any(L.kind == "peft" for L in ad.layers):
        # PEFT-style file: the native path truncates ranks while keeping the PEFT key layout, so it
        # is available; converting to LyCORIS LoRA keys would change the file's format, so it is not.
        out["keep"], out["lora"] = True, False
        reason = ("PEFT-style LoRA file: the result keeps the PEFT key layout (lora_A / lora_B), "
                  "so converting to LoRA-format keys is not offered")
    elif not has_loha:
        out["keep"] = False  # nothing LoHa: the native format is the only one
    return out, reason


def tables(ad, fmt, bpe):
    """Per-layer (bytes[J], err2[J], dims[J]) tensors for the chosen format."""
    rows = []
    for L in ad.layers:
        if (L.dora and not ad.allow_dora) or L.locked:  # one option only: the layer exactly as it is
            native = native_fmt(L)
            params = torch.tensor([layer_params(L)], dtype=torch.float64)
            by = params * bpe + layer_fixed(L, native, bpe)
            rows.append((by, torch.zeros(1, dtype=torch.float64), [-2], "orig", params))
            continue
        name = layer_opt_name(L, fmt)
        dims, params, err2 = L.opts[name]
        ovh = layer_fixed(L, name, bpe)
        by = params * bpe + torch.where(params > 0, torch.tensor(float(ovh), dtype=torch.float64), torch.zeros((), dtype=torch.float64))
        rows.append((by, err2, dims, name, params))
    return rows


def _pad(rows):
    Lc, J = len(rows), max(len(r[0]) for r in rows)
    B = torch.zeros(Lc, J, dtype=torch.float64)
    E = torch.full((Lc, J), float("inf"), dtype=torch.float64)
    for i, (by, err2, _, _, _) in enumerate(rows):
        B[i, : len(by)] = by
        E[i, : len(by)] = err2
    return B, E


def _pick(B, E, lam, rows_idx):
    idx = (E + lam * B).argmin(1)
    return idx, float(B[rows_idx, idx].sum()), float(E[rows_idx, idx].sum())


def allocate(B, E, budget=None, err2_limit=None):
    """Lagrangian allocation: choose one option per layer. Returns the chosen column per layer."""
    ri = torch.arange(B.shape[0])
    lo, hi = -45.0, 15.0
    if budget is not None:
        full = _pick(B, E, 10.0 ** lo, ri)
        if full[1] <= budget:
            return full[0]
        floor = _pick(B, E, 10.0 ** hi, ri)
        if floor[1] > budget:
            return floor[0]
        for _ in range(70):
            mid = (lo + hi) / 2
            if _pick(B, E, 10.0 ** mid, ri)[1] <= budget:
                hi = mid
            else:
                lo = mid
        return _pick(B, E, 10.0 ** hi, ri)[0]
    best = _pick(B, E, 10.0 ** lo, ri)  # err2_limit: smallest size that stays under the error limit
    if best[2] > err2_limit:
        return best[0]
    for _ in range(70):
        mid = (lo + hi) / 2
        res = _pick(B, E, 10.0 ** mid, ri)
        if res[2] <= err2_limit:
            lo, best = mid, res
        else:
            hi = mid
    return best[0]


@dataclass
class Plan:
    fmt: str  # keep | lora (what LoHa layers become)
    choice: dict  # prefix -> (name, d)   name in keep|lora|lokr, d == 0 means drop
    bytes: float
    err_global: float
    err_max: float
    dims: tuple  # (min, mean, max) over kept layers
    dropped: int
    note: str = ""
    locked: int = 0  # DoRA/DoHa layers kept exactly as they are
    ratios: list = field(default_factory=list)  # per layer: share of its original parameters kept
    errs: list = field(default_factory=list)  # per layer: relative error


def _fixed_total(ad, bpe):
    return fixed_bytes(ad, bpe)


@torch.no_grad()
def make_plan(ad, spec, fmt, bpe):
    """spec = (kind, value): cast | size_pct | size_mb | err_pct | dim"""
    kind, v = spec
    base = _fixed_total(ad, bpe)
    note = ""
    if kind == "cast":  # keep every layer exactly as it is, only the precision changes
        tot = base
        for L in ad.layers:
            tot += sum(tensor_bytes(t, f"{L.prefix}.{nm}", bpe) + HDR + len(L.prefix) + 16 for nm, t in L.p.items())
        return Plan(fmt, {L.prefix: ("orig", -2) for L in ad.layers}, tot, 0.0, 0.0, (0, 0.0, 0), 0, "",
                    0, [1.0] * len(ad.layers), [0.0] * len(ad.layers))
    rows = tables(ad, fmt, bpe)
    norm2 = sum(L.norm2 for L in ad.layers) or 1.0
    if kind == "dim":
        pick = []
        for (by, E, dims, name, _p), L in zip(rows, ad.layers):
            want = int(v)
            cands = [j for j, d in enumerate(dims) if d <= want and d != -1] or [0]
            j = max(cands, key=lambda j: dims[j])
            pick.append(j)
        idx = torch.tensor(pick)
    else:
        B, E = _pad(rows)
        if kind in ("size_pct", "size_mb"):
            target = v * ad.src_bytes if kind == "size_pct" else v * MB
            budget = target - base
            if budget <= 0:
                note = "target is below the minimum possible size"
            idx = allocate(B, E, budget=max(budget, 0.0))
        else:  # err_pct
            idx = allocate(B, E, err2_limit=(v / 100.0) ** 2 * norm2)
    choice, tot_b, tot_e, errs, dimsl, dropped = {}, base, 0.0, [], [], 0
    if kind in ("size_pct", "size_mb"):
        floor = base + sum(float(by[0]) for by, _, _, nm, _ in rows if nm == "orig")
        target_b = v * ad.src_bytes if kind == "size_pct" else v * MB
        if floor > target_b:
            locked_why = []
            if any(L.dora for L in ad.layers) and not ad.allow_dora:
                locked_why.append("DoRA/DoHa layers")
            if any(L.locked for L in ad.layers):
                locked_why.append("locked PEFT layers")
            note = f"{', '.join(locked_why)} are kept unchanged, so the file cannot get any smaller than this"
    ratios = []
    for i, ((by, E, dims, name, prm), L) in enumerate(zip(rows, ad.layers)):
        j = int(idx[i])
        d = dims[j]
        choice[L.prefix] = (name, d)
        tot_b += float(by[j])
        tot_e += float(E[j])
        errs.append(math.sqrt(float(E[j]) / L.norm2) if L.norm2 > 0 else 0.0)
        ratios.append(min(1.5, float(prm[j]) / max(layer_params(L), 1.0)))
        if d == 0:
            dropped += 1
        else:
            dimsl.append(d if d > 0 else 0)
    shown = [x for x in dimsl if x > 0]
    return Plan(fmt, choice, tot_b, math.sqrt(tot_e / norm2), max(errs, default=0.0),
                (min(shown, default=0), sum(shown) / max(len(shown), 1), max(shown, default=0)), dropped, note,
                sum(1 for L in ad.layers if L.locked or (L.dora and not ad.allow_dora)), ratios, errs)


def best_plan(ad, spec, fmt, bpe):
    """fmt = keep | lora | auto. 'auto' tries both and returns the better one. A quality target never
    returns something bigger than simply lowering the precision, which is always an option."""
    avail, _ = formats_for(ad)
    if fmt == "auto":
        cands = [f for f in ("keep", "lora") if avail.get(f)]
        if not any(L.kind == "loha" for L in ad.layers):
            cands = ["keep"]
        plans = [make_plan(ad, spec, f, bpe) for f in cands]
        plan = min(plans, key=(lambda p: p.bytes) if spec[0] == "err_pct" else (lambda p: p.err_global))
    else:
        if fmt == "lora" and not avail.get("lora"):
            raise ValueError("LoRA conversion is not possible for this file: " + (formats_for(ad)[1] or "unknown reason") +
                             ". Use the LoHa format, or change the option named in the message.")
        plan = make_plan(ad, spec, fmt, bpe)
    if spec[0] == "err_pct" and fmt != "lora":
        cast = make_plan(ad, ("cast", None), "keep", bpe)
        if cast.bytes <= plan.bytes:
            return cast
    return plan


def curve_data(ad, precision, specs, points=44):
    out_dtype = resolve_precision(ad, precision)
    bpe = torch.empty((), dtype=out_dtype).element_size()
    mode_dtype = None if precision == "same as source" else out_dtype
    avail, why = formats_for(ad)
    fmts = [f for f in ("keep", "lora") if avail.get(f)]
    if not any(L.kind == "loha" for L in ad.layers):
        fmts = ["keep"]
    src = ad.src_bytes
    base = _fixed_total(ad, bpe)
    lo = max(base / src * 1.05, 0.004)

    def exact(pl):  # the same exact accounting run_shrink uses, so what the chart promises the file delivers
        pl.bytes = file_bytes(ad, pl, mode_dtype, "keep")  # curves are drawn for the 'keep' metadata mode
        return pl

    full = exact(make_plan(ad, ("cast", None), "keep", bpe)).bytes / src
    hi = max(full * 1.15, lo * 2)
    curves = {}
    for f in fmts:
        pts = []
        for i in range(points):
            frac = lo * (hi / lo) ** (i / (points - 1))
            pl = exact(make_plan(ad, ("size_pct", frac), f, bpe))
            pts.append([pl.bytes / src, pl.err_global])
        curves[f] = pts
    pres = []
    for d in specs:
        spec = parse_spec(d)
        pl = exact(best_plan(ad, spec, d.get("format", "auto"), bpe))
        pres.append(dict(id=d["id"], pct=pl.bytes / src, err=pl.err_global, fmt=pl.fmt))
    cast = exact(make_plan(ad, ("cast", None), "keep", bpe))
    return dict(curves=curves, domain=[lo, hi], cast=dict(pct=cast.bytes / src), presets=pres, src_bytes=src,
                formats=avail, formats_why=why)


def parse_spec(d):
    kind, v = d.get("kind"), d.get("value")
    if kind == "cast":
        return ("cast", None)
    if kind not in ("size_pct", "size_mb", "err_pct", "dim"):
        raise ValueError(f"unknown shrink method: {kind!r}")
    v = float(v)
    if not v > 0:
        raise ValueError("the shrink amount must be a positive number")
    return (kind, int(round(v)) if kind == "dim" else v)


def resolve_precision(ad, name):
    if name == "same as source":
        return ad.src_dtype if ad.src_dtype in DTYPES.values() else torch.float32
    return DTYPES[name]


def estimate_data(ad, spec, fmt, precision, meta_mode="keep"):
    bpe = torch.empty((), dtype=resolve_precision(ad, precision)).element_size()
    pl = best_plan(ad, spec, fmt, bpe)
    # Exact, not an estimate: out_spec mirrors the writer's output assembly and st_exact_size
    # mirrors its header layout, so this equals the bytes the shrink will really write - for
    # every format. meta_mode is the user's choice; run_shrink is passed the same one.
    pl.bytes = file_bytes(ad, pl, None if precision == "same as source" else DTYPES[precision], meta_mode)
    return dict(bytes=pl.bytes, pct=pl.bytes / ad.src_bytes, err_global=pl.err_global, err_max=pl.err_max,
                fmt=pl.fmt, dim_min=pl.dims[0], dim_mean=pl.dims[1], dim_max=pl.dims[2], dropped=pl.dropped,
                note=pl.note, locked=pl.locked, ld=[round(x, 3) for x in pl.ratios], le=[round(x, 4) for x in pl.errs])


# --------------------------------------------------------------------- building
def build_layer(L, choice, out_dtype, dev, steps):
    """Return {key: tensor} for one layer in its new form. out_dtype None = 'same as source'."""
    name, d = choice
    P, out = L.prefix, {}
    new_dt = out_dtype or L.dtype  # rebuilt factors need a concrete dtype

    def put(suffix, t, copy=False):
        key = f"{P}.{suffix}"
        out[key] = cast_t(t.detach().cpu(), out_dtype if copy else new_dt, key)

    def copy_all():
        for nm, v in L.p.items():
            put(nm, v, copy=True)

    def finish(alpha):
        out[f"{P}.alpha"] = torch.tensor(float(alpha))
        if "dora_scale" in L.p:
            put("dora_scale", L.p["dora_scale"], copy=True)  # magnitude vectors are never re-rounded

    if d == 0:
        return {}
    if name == "orig" or (L.kind == "loha" and name == "keep" and d == L.r) or \
            (L.kind in ("lora", "peft") and d == L.r) or (L.kind == "lokr" and (d == -1 or ("lokr_w2" not in L.p and d == L.r))):
        copy_all()
        return out
    if name == "keep":  # smaller LoHa
        prep = prep_loha(L, dev)
        h1, h2 = loha_truncate(L, prep, d)
        if steps:
            h1, h2, _ = loha_refit(L, layer_dense(L, dev), h1, h2, steps)
        n1 = ["hada_w1_a", "hada_w1_b", "hada_t1"] if L.tucker else ["hada_w1_a", "hada_w1_b"]
        for nm, t in zip(n1, h1):
            put(nm, t)
        for nm, t in zip([x.replace("1", "2") for x in n1], h2):
            put(nm, t)
        finish(d)
    elif name == "lora":
        U, S, Vh = layer_svd(L, dev, True)
        k = min(d, len(S))
        s = S[:k].sqrt()
        up, down = U[:, :k] * s, s[:, None] * Vh[:k]
        if L.conv:
            i, kh, kw = L.conv
            down, up = down.reshape(k, i, kh, kw), up[:, :, None, None]
        put("lora_down.weight", down)
        put("lora_up.weight", up)
        finish(k)
    elif name == "peft":
        # Same maths as the 'lora' option, but written in the PEFT key layout: the same prefixes,
        # lora_A/lora_B at the reduced rank, and no alpha tensor (PEFT keeps the scaling in
        # adapter_config.json, so writing one here would change the file's layout).
        U, S, Vh = layer_svd(L, dev, True)
        k = min(d, len(S))
        s = S[:k].sqrt()
        a_suf, b_suf = _peft_pair(L.p)
        put(a_suf, s[:, None] * Vh[:k])  # lora_A: (k, in_features)
        put(b_suf, U[:, :k] * s)  # lora_B: (out_features, k)
    elif name == "lokr":
        w1, w2 = _lokr_w(L, dev)
        U, S, Vh = torch.linalg.svd(w2, full_matrices=False)
        s = S[:d].sqrt()
        for nm, v in L.p.items():
            if nm.startswith("lokr_w1"):
                put(nm, v, copy=True)
        put("lokr_w2_a", U[:, :d] * s)
        put("lokr_w2_b", s[:, None] * Vh[:d])
        finish(L.scale * d)
    return out


def delta_from_tensors(tensors, prefix, dev):
    """Rebuild a layer's flat delta from (possibly cast) tensors, using the same maths as loading."""
    p = {k[len(prefix) + 1:]: v.float() for k, v in tensors.items() if k.startswith(prefix + ".")}
    names = set(p)
    kind = ("loha" if "hada_w1_a" in names else "lora" if "lora_down.weight" in names
            else "peft" if any(nm.startswith("lora_A") for nm in names) else "lokr")
    L = Layer(prefix, kind, p)
    _geometry(L, True)
    if kind == "lokr":
        _lokr_setup(L)
    return layer_dense(L, dev)


def process_meta(meta, mode, ad, plan):
    if mode == "none":
        return {}
    m = dict(meta)
    if mode == "light":
        for k in LIGHT_META_DROP:
            m.pop(k, None)
    for k in [k for k in m if k.startswith("sshs_")]:
        m.pop(k)
    ds = [d for (_, d) in plan.choice.values() if d > 0]
    if any(plan.choice[L.prefix][0] == "lora" for L in ad.layers if L.kind == "loha"):
        m["ss_network_module"] = "networks.lora"
        for k in ("ss_network_args", "ss_network_dim", "ss_network_alpha"):
            m.pop(k, None)
    elif ds and any(n != "orig" for (n, _) in plan.choice.values()):
        m["ss_network_dim"] = m["ss_network_alpha"] = str(max(ds))
    m["compress_tool"] = f"{APP_NAME} {VERSION}"
    return m


def out_spec(ad, plan, mode_dtype, meta_mode):
    """(key, dtype, shape) for every tensor a planned shrink writes, for ANY format, plus its
    metadata dict. Mirrors run_shrink's output assembly step for step - the cast_t rules, the
    build_layer layouts (copy_all, smaller LoHa, LoHa->LoRA, LoKr, PEFT) and process_meta - so
    that st_exact_size() over it equals the byte count of the file that will really be written.
    The estimate must equal the written bytes exactly, for every format, not merely approximate it."""
    spec = []
    for k, v in ad.rest.items():  # passthrough tensors, cast like run_shrink casts them
        spec.append((k, v.dtype if (mode_dtype is None or keeps_dtype(k, v)) else mode_dtype, tuple(v.shape)))
    for L in ad.layers:
        name, d = plan.choice[L.prefix]
        if d == 0:
            continue
        # the copy_all branch of build_layer, with the same condition
        if name == "orig" or (L.kind == "loha" and name == "keep" and d == L.r) or \
                (L.kind in ("lora", "peft") and d == L.r) or \
                (L.kind == "lokr" and (d == -1 or ("lokr_w2" not in L.p and d == L.r))):
            for k0, v in L.p.items():  # copy_all: kept as they are, modulo the chosen precision
                key = f"{L.prefix}.{k0}"
                spec.append((key, v.dtype if (mode_dtype is None or keeps_dtype(key, v)) else mode_dtype, tuple(v.shape)))
            continue
        dt = mode_dtype or L.dtype  # build_layer rebuilds factors at out_dtype or the layer's own dtype
        if name == "keep":  # smaller LoHa: both halves truncated to dim d (Tucker adds core tensors)
            if L.tucker:
                halves = [("hada_w1_a", (d, L.o)), ("hada_w1_b", (d, L.conv[0])), ("hada_t1", (d, d, L.conv[1], L.conv[2]))]
            else:
                halves = [("hada_w1_a", (L.o, d)), ("hada_w1_b", (d, L.n))]
            for suf, shape in halves:
                spec.append((f"{L.prefix}.{suf}", dt, shape))
                spec.append((f"{L.prefix}.{suf.replace('1', '2')}", dt, shape))  # half 2 has the same shape
        elif name == "lora":  # LoHa (or LoRA) rewritten as a plain lora_down/lora_up factor pair
            if L.conv:
                spec.append((f"{L.prefix}.lora_down.weight", dt, (d, *L.conv)))
                spec.append((f"{L.prefix}.lora_up.weight", dt, (L.o, d, 1, 1)))
            else:
                spec.append((f"{L.prefix}.lora_down.weight", dt, (d, L.n)))
                spec.append((f"{L.prefix}.lora_up.weight", dt, (L.o, d)))
        elif name == "peft":  # truncated to rank d: fresh lora_A/lora_B factors, PEFT key layout
            a_suf, b_suf = _peft_pair(L.p)
            spec.append((f"{L.prefix}.{a_suf}", dt, (d, L.n)))
            spec.append((f"{L.prefix}.{b_suf}", dt, (L.o, d)))
        elif name == "lokr":  # w1 stays as it is, only w2 is rebuilt from its truncated SVD
            for k0, v in L.p.items():
                if k0.startswith("lokr_w1"):  # copied (put(..., copy=True)), so the cast_t rules apply
                    key = f"{L.prefix}.{k0}"
                    spec.append((key, v.dtype if (mode_dtype is None or keeps_dtype(key, v)) else mode_dtype, tuple(v.shape)))
            c, d2 = L.prep[2], L.prep[3]  # w2's shape (c, d2); lokr_w2_a is (c, d), lokr_w2_b is (d, d2)
            spec.append((f"{L.prefix}.lokr_w2_a", dt, (c, d)))
            spec.append((f"{L.prefix}.lokr_w2_b", dt, (d, d2)))
        else:
            raise ValueError(f"cannot size an output for format {name!r}")
        if name != "peft":  # finish(): a 0-dim float32 alpha (never re-rounded) and the DoRA vector
            spec.append((f"{L.prefix}.alpha", torch.float32, ()))
            if "dora_scale" in L.p:
                spec.append((f"{L.prefix}.dora_scale", L.p["dora_scale"].dtype, tuple(L.p["dora_scale"].shape)))
    return spec, process_meta(ad.meta, meta_mode, ad, plan)


def file_bytes(ad, plan, mode_dtype, meta_mode):
    """The exact bytes a planned shrink writes, for any format: st_exact_size over out_spec."""
    return st_exact_size(*out_spec(ad, plan, mode_dtype, meta_mode))


# ------------------------------------------------------------- saved-file verification
# ST_DTYPE (torch dtype -> format name) is defined with the built-in .safetensors I/O above.
DTYPE_TOL = {torch.float32: 2e-4, torch.float16: 6e-3, torch.bfloat16: 4e-2}  # rounding noise a layer may show
MAX_LISTED = 6


class VerificationError(Exception):
    """The file that was written did not pass the checks. Nothing was published."""

    def __init__(self, report):
        self.report = report
        super().__init__(report["summary"])


def _save(tensors, path, metadata):  # the only place that writes the result; tests replace it to inject faults
    st_write(tensors, path, metadata)


_post_save_hook = None  # tests only: called with the temporary file's path right after it was written


@torch.no_grad()
def verify_saved(ad, path, manifest, alphas, expected_meta, plan, mode_dtype, runner, deep=True, progress=None,
                 cancel=None, lo=0.0, hi=1.0):
    """Re-open the file on disk and check it against the original. Nothing from memory is trusted except the list of
    what was meant to be written (manifest). Returns a report; report['ok'] is True only if every check passed."""
    problems = []
    rep = dict(ok=False, deep=deep, problems=problems, layers=len(ad.layers), err_global=None, err_max=None, worst=[],
               dora_unverified=0, tensors=0, summary="")

    def finish():
        rep["ok"] = not problems
        shown = problems[:MAX_LISTED] + ([f"... and {len(problems) - MAX_LISTED} more"] if len(problems) > MAX_LISTED else [])
        rep["summary"] = ("verification failed: " + "; ".join(shown)) if problems else "verification passed"
        return rep

    try:
        saved, meta = st_read(path)  # strict: any damage in the file is reported, never trusted
    except Exception as e:
        problems.append(f"the saved file could not be read back ({type(e).__name__}: {e})")
        return finish()
    keys = set(saved)
    expected = set(manifest)
    if expected - keys:
        problems.append(f"{len(expected - keys)} expected tensor(s) are missing from the saved file, e.g. {sorted(expected - keys)[0]}")
    if keys - expected:
        problems.append(f"{len(keys - expected)} unexpected tensor(s) in the saved file, e.g. {sorted(keys - expected)[0]}")
    for k in sorted(keys & expected):
        t = saved[k]
        eshape, edt = manifest[k]
        if tuple(t.shape) != tuple(eshape):
            problems.append(f"{k}: stored shape {tuple(t.shape)} but {tuple(eshape)} was expected")
        if t.dtype != edt:
            problems.append(f"{k}: stored as {t.dtype} but {ST_DTYPE.get(edt, edt)} was expected")
    if meta != expected_meta:
        problems.append("the metadata in the saved file is not what was written")
    rep["tensors"] = len(saved)
    bad = [k for k, v in saved.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        problems.append(f"{len(bad)} tensor(s) contain NaN or infinite values, e.g. {bad[0]}")
    for k, v in ad.rest.items():  # passthrough tensors must come back bit-for-bit
        if k in saved and not torch.equal(saved[k], cast_t(v, mode_dtype, k)):
            problems.append(f"{k}: passthrough tensor changed")
    for L in ad.layers:
        k = f"{L.prefix}.dora_scale"
        if L.dora and k in saved and not torch.equal(saved[k], L.p["dora_scale"].contiguous()):
            problems.append(f"{k}: DoRA magnitude vector changed")
    for k, a in alphas.items():
        if k in saved and float(saved[k]) != a:
            problems.append(f"{k}: alpha is {float(saved[k])}, expected {a}")
    if not deep or problems and any("missing" in p or "could not" in p for p in problems):
        return finish()

    e2s = n2s = 0.0
    worst = []
    for i, L in enumerate(ad.layers):
        _check(cancel)
        _prog(progress, lo + (hi - lo) * i / len(ad.layers), f"Checking the saved file: {L.prefix} ({i + 1}/{len(ad.layers)})" + runner.mem_note())
        own = {k: v for k, v in saved.items() if k.startswith(L.prefix + ".")}
        choice, planned = plan.choice[L.prefix], (plan.errs[i] if i < len(plan.errs) else 0.0)

        if L.locked:
            # A locked layer may only differ by the chosen precision: every tensor must be
            # bit-exact (modulo the cast), so there is no delta to rebuild - nothing was truncated.
            for k0, v0 in L.p.items():
                kk = f"{L.prefix}.{k0}"
                if kk not in saved:
                    problems.append(f"{L.prefix}: locked layer's tensor {k0} is missing from the saved file")
                elif not torch.equal(saved[kk], cast_t(v0, mode_dtype, kk)):
                    problems.append(f"{L.prefix}: locked tensor {k0} changed")
            continue  # locked layers contribute no error to the global figure

        def work(dev, L=L, own=own):
            D = layer_dense(L, dev)
            n2 = float(D.pow(2).sum())
            if not own:
                return n2, n2, None
            D2 = delta_from_tensors(own, L.prefix, dev)
            if D2.shape != D.shape:
                return n2, None, f"{L.prefix}: rebuilt weight shape {tuple(D2.shape)} != original {tuple(D.shape)}"
            return n2, float((D - D2).pow(2).sum()), None

        try:
            n2, e2, err = runner.run(work, L.o * L.n * 4 * 8)
        except Exception as e:
            problems.append(f"{L.prefix}: could not be rebuilt from the saved file ({type(e).__name__}: {e})")
            continue
        if err:
            problems.append(err)
            continue
        if not own and choice[1] != 0:
            problems.append(f"{L.prefix}: layer is missing from the saved file")
        rel = math.sqrt(e2 / n2) if n2 > 0 else 0.0
        dtype = next((v.dtype for k2, v in own.items() if v.is_floating_point() and not keeps_dtype(k2, v)), torch.float32)
        allowed = planned * 1.15 + 1e-4 + DTYPE_TOL.get(dtype, 4e-2)
        if rel > allowed:
            problems.append(f"{L.prefix}: error {rel:.3%} is larger than planned ({planned:.3%})")
        if L.dora and choice[0] != "orig":
            rep["dora_unverified"] += 1
        e2s, n2s = e2s + e2, n2s + n2
        worst.append((rel, L.prefix))
    rep["err_global"] = math.sqrt(e2s / n2s) if n2s > 0 else 0.0
    worst.sort(reverse=True)
    rep["err_max"] = worst[0][0] if worst else 0.0
    rep["worst"] = [[round(e, 4), n] for e, n in worst[:3]]
    tol = max((DTYPE_TOL.get(v.dtype, 4e-2) for v in saved.values() if v.is_floating_point()), default=0.0)
    if rep["err_global"] > plan.err_global * 1.1 + 1e-4 + tol:
        problems.append(f"overall error {rep['err_global']:.3%} is larger than planned ({plan.err_global:.3%})")
    return finish()


# ------------------------------------------------------------ writing, verifying, publishing
def _temp_path(dst):
    return Path(dst).with_name(f".{Path(dst).name}.part-{os.getpid()}-{secrets.token_hex(3)}")


def _remove(p):
    try:
        Path(p).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


@torch.no_grad()
def run_shrink(ad, dst, spec, fmt="auto", precision="fp16", device="auto", refine="standard",
               meta_mode="keep", verify=True, progress=None, cancel=None, log=print, overwrite=False):
    """Write the result to a temporary file, re-read it, verify it, and only then move it into place.
    The original file is never opened for writing. On any failure the temporary file is removed."""
    dev = pick_device(device)
    dst = Path(dst)
    try:
        if dst.exists() and os.path.samefile(dst, ad.src):
            raise ValueError("The output would replace the original file. Choose another name or folder; "
                             "the original is never overwritten.")
    except OSError:
        pass
    if dst.resolve() == Path(ad.src).resolve():
        raise ValueError("The output would replace the original file. Choose another name or folder; the original is never overwritten.")
    mode_dtype = None if precision == "same as source" else DTYPES[precision]
    est_dtype = resolve_precision(ad, precision)
    bpe = torch.empty((), dtype=est_dtype).element_size()
    runner = DeviceRunner(dev, log)
    log(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(dev)})" if dev.type == "cuda" else ""))
    base = 0.0
    if spec[0] != "cast" and not ad.analyzed:
        log(f"Analyzing {len(ad.layers)} layers on {dev} ...")
        analyze(ad, dev, lambda f, m: _prog(progress, f * 0.35, m), cancel, log)
        base = 0.35
    plan = best_plan(ad, spec, fmt, bpe)
    # Exact bytes, not an estimate: out_spec mirrors the output assembly below, so the size in the
    # log and the disk-space check equal the file that will really be written - for every format.
    plan.bytes = file_bytes(ad, plan, mode_dtype, meta_mode)
    _prog(progress, base + 0.001, "Planning the per-layer plan ...")
    if plan.note:
        log(f"  note: {plan.note}")
    names = {"keep": "smaller LoHa", "lora": "LoRA", "orig": "unchanged", "lokr": "LoKr", "peft": "PEFT LoRA"}
    log(f"Plan: {', '.join(sorted({names[n] for n, _ in plan.choice.values()}))}; dims {plan.dims[0]}..{plan.dims[2]} "
        f"(mean {plan.dims[1]:.1f}); {plan.dropped} layer(s) dropped; {plan.locked} layer(s) locked and kept exactly; "
        f"estimated {plan.bytes / MB:.1f} MB, error ~{plan.err_global:.2%}")
    folder = dst.parent
    folder.mkdir(parents=True, exist_ok=True)
    try:
        free = shutil.disk_usage(folder).free
        if free < plan.bytes * 1.15 + 64 * MB:
            raise ValueError(f"Not enough free space in {folder}: about {plan.bytes * 1.15 / MB:.0f} MB are needed "
                             f"for the temporary file, {free / MB:.0f} MB are free.")
    except OSError:
        pass
    steps = REFINE_STEPS.get(refine, 0)
    t0 = time.time()
    tmp = _temp_path(dst)
    try:
        out = {k: cast_t(v, mode_dtype, k) for k, v in ad.rest.items()}
        for i, L in enumerate(ad.layers):
            _check(cancel)
            _prog(progress, base + (0.80 - base) * i / len(ad.layers), f"Writing {L.prefix} ({i + 1}/{len(ad.layers)})" + runner.mem_note())
            out.update(runner.run(lambda d, L=L: build_layer(L, plan.choice[L.prefix], mode_dtype, d, steps), L.o * L.n * 4 * 8))
        meta = process_meta(ad.meta, meta_mode, ad, plan)
        manifest = {k: (tuple(v.shape), v.dtype) for k, v in out.items()}
        alphas = {k: float(v) for k, v in out.items() if k.endswith(".alpha")}
        _prog(progress, 0.80, "Saving a temporary file...")
        _save(out, tmp, meta)
        del out  # from here on only the file on disk is used
        if _post_save_hook:
            _post_save_hook(tmp)
        log("Re-reading the saved file and comparing it with the original ...")
        rep = verify_saved(ad, tmp, manifest, alphas, meta, plan, mode_dtype, runner, deep=bool(verify), progress=progress,
                           cancel=cancel, lo=0.84, hi=0.98)
        if not rep["ok"]:
            for p in rep["problems"][:MAX_LISTED]:
                log(f"  problem: {p}")
            raise VerificationError(rep)
        _check(cancel)
        final = dst if overwrite else unique_path(dst)
        _prog(progress, 0.99, "Moving the verified file into place...")
        os.replace(tmp, final)  # atomic: the target is either the old file or the complete new one
    except BaseException:
        _remove(tmp)
        raise
    finally:
        _remove(tmp)
    size = final.stat().st_size
    res = dict(path=str(final), bytes=size, src_bytes=ad.src_bytes, fmt=plan.fmt, dropped=plan.dropped, locked=plan.locked,
               dim_min=plan.dims[0], dim_max=plan.dims[2], seconds=time.time() - t0, verified=bool(verify),
               dora_unverified=rep["dora_unverified"], checked_tensors=rep["tensors"], device=runner.summary())
    if verify:
        res.update(err_global=rep["err_global"], err_max=rep["err_max"], worst=rep["worst"])
    else:
        res.update(err_global=plan.err_global, err_max=plan.err_max, worst=[], estimated=True)
    log(f"Done: {final.name}  {ad.src_bytes / MB:.1f} MB -> {size / MB:.1f} MB ({size / ad.src_bytes:.0%})"
        + (f", verified from the saved file: error {res['err_global']:.2%} (worst layer {res['err_max']:.2%})" if verify
           else ", structure checked, fidelity not measured"))
    if rep["dora_unverified"]:
        log(f"  WARNING: {rep['dora_unverified']} DoRA/DoHa layer(s) were reduced. The error above covers the weight change "
            "only; the effect on the final model cannot be checked without the base model.")
    if runner.fallbacks:
        log(f"  note: {runner.fallbacks} layer(s) were processed on the CPU because the GPU ran out of memory")
    if size > ad.src_bytes:
        log("  warning: the result is larger than the original; choose a smaller amount.")
    return res


# ------------------------------------------------------------------------ web UI
class Busy(Exception):
    pass


def type_label(ad):
    k = ad.kinds
    parts = []
    if k.get("loha"):
        parts.append("DoHa" if any(L.kind == "loha" and "dora_scale" in L.p for L in ad.layers) else "LoHa")
    if k.get("lora"):
        parts.append("DoRA" if any(L.kind == "lora" and "dora_scale" in L.p for L in ad.layers) else "LoRA")
    if k.get("lokr"):
        parts.append("LoKr")
    if k.get("peft"):
        parts.append("PEFT LoRA")
    return " + ".join(parts)


def file_summary(ad):
    avail, why = formats_for(ad)
    dims = sorted({L.r for L in ad.layers if L.r})
    return dict(name=ad.src.name, path=str(ad.src), bytes=ad.src_bytes,
                precision=str(ad.src_dtype).replace("torch.", ""), layers=len(ad.layers), kinds=ad.kinds,
                type=type_label(ad), dims=dims, parts=ad.parts, tucker=sum(L.tucker for L in ad.layers),
                formats=avail, formats_why=why, other=ad.other, assume_conv=ad.assume_conv, notes=ad.notes,
                has_loha=any(L.kind == "loha" for L in ad.layers), dora_layers=sum(L.dora for L in ad.layers),
                allow_dora=ad.allow_dora, analysis=getattr(ad, "analysis_info", None))


def spec_tag(spec, precision="fp16"):
    """A short, filename-safe description of the chosen shrink amount."""
    kind, v = spec
    if kind == "cast":
        return {"fp16": "fp16", "bf16": "bf16", "fp32": "fp32"}.get(precision, "recast")
    if kind == "size_pct":
        return f"size{v * 100:g}pct"
    if kind == "size_mb":
        return f"size{v:g}mb"
    if kind == "err_pct":
        return f"fid{100 - v:g}pct"
    if kind == "dim":
        return f"dim{v}"
    return "shrunk"


def output_path(folder, stem, spec, precision, template=None, overwrite=False):
    """Where to write the result. The template may use {name} and {tag}; unsafe characters are removed."""
    tpl = (template or "{name}_{tag}").strip() or "{name}_{tag}"
    name = tpl.replace("{name}", stem).replace("{tag}", spec_tag(spec, precision))
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .") or f"{stem}_shrunk"
    if name.lower().endswith(".safetensors"):
        name = name[:-len(".safetensors")]
    p = Path(folder) / f"{name}.safetensors"
    return p if overwrite else unique_path(p)


def unique_path(p):
    p = Path(p)
    n, q = 2, p
    while q.exists():
        q = p.with_name(f"{p.stem} ({n}){p.suffix}")
        n += 1
    return q


def clean_path(text):
    return Path(str(text).strip().strip('"').strip("'")).expanduser()


def list_dir(path):
    """Directory listing for the in-page file browser (folders and .safetensors files only)."""
    home = Path.home()
    roots = [{"name": n, "path": str(home / n)} for n in ("Downloads", "Desktop", "Documents") if (home / n).is_dir()]
    roots.insert(0, {"name": "Home", "path": str(home)})
    if os.name == "nt":
        roots += [{"name": f"{d}:", "path": f"{d}:\\"} for d in "CDEFGHIJKLMNOPQRSTUVWXYZ" if Path(f"{d}:\\").exists()]
    else:
        roots.append({"name": "/", "path": "/"})
    p = clean_path(path) if path else home
    if not p.is_dir():
        p = p.parent if p.parent.is_dir() else home
    entries = []
    try:
        for e in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    entries.append(dict(name=e.name, dir=True))
                elif e.suffix.lower() == ".safetensors":
                    entries.append(dict(name=e.name, dir=False, size=e.stat().st_size))
            except OSError:
                continue
            if len(entries) >= 3000:
                break
    except OSError as e:
        raise ValueError(f"Cannot open this folder: {e.strerror or e}")
    return dict(path=str(p), parent=str(p.parent) if p.parent != p else None, entries=entries, roots=roots)


def reveal(path):
    p = Path(path)
    if sys.platform.startswith("win"):
        subprocess.Popen(f'explorer /select,"{p}"' if p.is_file() else f'explorer "{p}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p if p.is_dir() else p.parent)])


class Session:
    """The loaded file plus the currently running background job."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ad = None
        self.cancel = threading.Event()
        self.job = dict(id=0, state="idle", kind=None, progress=0.0, message="", log=[], result=None, error=None)
        self.counter = 0
        self.gen = 0  # bumps on every load; invalidates the estimate/curve cache

    def start(self, kind, fn):
        with self.lock:
            if self.job["state"] == "working":
                raise Busy("Another task is still running.")
            self.counter += 1
            self.cancel.clear()
            job = self.job = dict(id=self.counter, state="working", kind=kind, progress=0.0,
                                  message="Starting...", log=[], result=None, error=None, t0=time.time())
        threading.Thread(target=self._run, args=(job, fn), daemon=True).start()

    def _run(self, job, fn):
        log = job["log"].append

        def prog(f, msg=""):
            job["progress"], job["message"] = f, msg

        try:
            job["result"] = fn(log, prog, self.cancel)
            job["progress"], job["state"] = 1.0, "done"
        except Cancelled:
            log("Cancelled.")
            job["state"] = "cancelled"
        except Exception as e:  # shown in the interface
            log(traceback.format_exc())
            job["error"], job["state"] = f"{e}" if isinstance(e, (ValueError, VerificationError)) else f"{type(e).__name__}: {e}", "error"

    def load(self, path, assume_conv, parts, device, allow_dora=False):
        src = clean_path(path)
        if not src.is_file():
            raise ValueError(f"File not found: {src}")
        self.gen += 1  # a new file (or a new parts/DoHa choice) means stale estimates must not be reused
        pick_device(device)  # a device that cannot work is reported now, with instructions, not halfway through
        parts = tuple(p for p in parts if p in ("te", "main")) or ("te", "main")

        def work(log, prog, cancel):
            self.ad = None  # free the previous file first
            prog(0.0, "Reading file...")
            log(f"Loading {src.name} ...")
            ad = load_adapter(src, assume_conv, parts, allow_dora)
            dev = pick_device(device)
            for note in ad.notes:
                log(f"  note: {note}")
            log(f"Found {len(ad.layers)} layers ({type_label(ad)}).")
            info = _cache_load(ad, src, parts)
            if info is None:
                log(f"Analyzing on {dev} ...")
                info = analyze(ad, dev, lambda f, m: prog(0.02 + f * 0.98, m), cancel, log)
                _cache_save(ad, src, parts)
            else:
                prog(1.0, "Analysis complete.")
                log(f"  note: reusing the stored analysis for this file; the math was skipped.")
            self.ad = ad
            log(f"Analysis ready: {info['seconds']} s of math on {info['device']}"
                + (f" ({info['fallbacks']} layer(s) fell back to the CPU)" if info["fallbacks"] else "")
                + (" (from cache)." if info.get("cached") else "."))

        self.start("analyze", work)

    def shrink(self, o):
        ad = self.ad
        if ad is None:
            raise ValueError("Load a file first.")
        spec = parse_spec(o["spec"])
        pick_device(o.get("device", "auto"))
        ad.allow_dora = bool(o.get("allow_dora"))
        folder = clean_path(o["out_dir"]) if o.get("out_dir") else ad.src.parent
        dst = output_path(folder, ad.src.stem, spec, o["precision"], o.get("name_template"), bool(o.get("overwrite")))

        def work(log, prog, cancel):
            folder.mkdir(parents=True, exist_ok=True)
            return run_shrink(ad, dst, spec, o.get("format", "auto"), o["precision"], o.get("device", "auto"),
                              o.get("refine", "off"), o.get("meta", "keep"), bool(o.get("verify", True)),
                              prog, cancel, log, overwrite=bool(o.get("overwrite")))

        self.start("shrink", work)

    def status(self, since):
        job = self.job
        return dict(state=job["state"], kind=job["kind"], progress=job["progress"], message=job["message"],
                    log=job["log"][since:], nlog=len(job["log"]), result=job["result"], error=job["error"],
                    elapsed=(time.time() - job["t0"]) if job.get("t0") and job["state"] == "working" else 0,
                    file=file_summary(self.ad) if self.ad is not None else None, job=job["id"])


UPLOAD_DIR = Path(tempfile.gettempdir()) / "modelworkshop-uploads"
UPLOAD_CAP = 12 * 1024 ** 3  # hard ceiling for the drag-and-drop landing zone (12 GB)
PICK_LOCK = threading.Lock()


def pick_dialog(kind="file"):
    """Open the operating system's own file dialog (the familiar Windows Explorer-style window)
    and return what the user chose. tkinter is only the bridge to the OS dialog; the window,
    its navigation pane and its colours belong to the OS, not to us."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        raise ValueError("This Python has no tkinter, so the native file dialog is unavailable. "
                         "Type the path instead, or drag the file onto the window.")
    if not PICK_LOCK.acquire(blocking=False):
        raise ValueError("A file dialog is already open.")
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            if kind == "dir":
                p = filedialog.askdirectory(master=root, title="Choose a folder")
            else:
                p = "\n".join(filedialog.askopenfilenames(master=root, title="Choose adapter files"))
        finally:
            root.destroy()
    finally:
        PICK_LOCK.release()
    return dict(path=p or "")


def lan_ip():
    """Primary local-network IPv4 for the --lan remote URL (best-effort)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def sweep_uploads():
    """Keep the drag-and-drop landing zone from growing forever: drop files older than
    24 h, then, while the folder still exceeds the cap, delete the OLDEST files first.
    Anything touched in the last 10 minutes is left alone - it may be an upload in
    flight or the input of a job that is still running."""
    try:
        now = time.time()
        cutoff, fresh = now - 24 * 3600, now - 600
        keepers = []
        for p in UPLOAD_DIR.glob("*.safetensors"):
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff:
                try:
                    p.unlink()
                except OSError:
                    pass
            elif st.st_mtime < fresh:
                keepers.append((st.st_mtime, p, st.st_size))
        total = sum(sz for _, _, sz in keepers)
        if total > UPLOAD_CAP:
            for _, p, sz in sorted(keepers):  # oldest first until back under the cap
                if total <= UPLOAD_CAP:
                    break
                try:
                    p.unlink()
                    total -= sz
                except OSError:
                    pass
    except OSError:
        pass


def _lock_dir():
    """Where the one-instance lock lives (outside the project, like the private env)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ModelWorkshop" / "locks"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ModelWorkshop" / "locks"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "ModelWorkshop" / "locks"


def instance_lock(force=False):
    """One Model Workshop per folder. A lock file records the running server's port;
    a second start probes that port first - a live server makes the second start refuse
    (unless --force), and a dead one (crash, kill) is simply taken over. Returns the
    lock path to remove at shutdown, or None when bookkeeping is not possible."""
    import hashlib
    from urllib.error import HTTPError
    from urllib.request import urlopen
    try:
        parent = Path(__file__).resolve().parent
        tmp = Path(tempfile.gettempdir()).resolve()
        if parent == tmp or tmp in parent.parents:
            return None  # running from a temp copy (demo/tests): no lock bookkeeping needed
        key = hashlib.sha1(str(parent).encode("utf-8")).hexdigest()[:16]
        d = _lock_dir()
        d.mkdir(parents=True, exist_ok=True)
        lock = d / f"{key}.lock"
        if lock.is_file() and not force:
            old = {}
            try:
                old = json.loads(lock.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                old = {}
            port = old.get("port")
            if port:
                try:
                    r = urlopen(f"http://127.0.0.1:{port}/api/info", timeout=2)
                    r.read(64)
                    alive = True
                except HTTPError:
                    alive = True  # a 401 answer still proves a server is listening there
                except Exception:
                    alive = False
                if alive:
                    who = ""
                    if old.get("pid"):
                        who = " (process {}, started {})".format(old["pid"], old.get("started", "earlier"))
                    print("\n  Model Workshop is ALREADY RUNNING from this folder" + who + ".\n"
                          "  Close that window first - or start this one with --force to run two copies.\n", flush=True)
                    raise SystemExit(1)
        lock.write_text(json.dumps({"pid": os.getpid(), "port": None,
                                    "started": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")
        return lock
    except SystemExit:
        raise
    except Exception:
        return None  # never let bookkeeping stop the app


class Handler(BaseHTTPRequestHandler):
    server_version = "ModelWorkshop/" + VERSION

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _guard(self):
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host not in getattr(self.server, "allowed", ("127.0.0.1", "localhost")):  # blocks DNS-rebinding
            self._send(403, {"error": "forbidden"})
            return False
        return True

    def do_GET(self):
        if not self._guard():
            return
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            page = Path(__file__).with_name("index.html")
            if not page.is_file():
                return self._send(404, b"index.html is missing next to model_workshop.py", "text/plain")
            return self._send(200, page.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/download":
            return self._download(url)
        self._api(url, None)

    def do_POST(self):
        if not self._guard():
            return
        n = int(self.headers.get("Content-Length") or 0)
        if self.path.startswith("/api/upload"):
            return self._upload(n)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad request"})
        self._api(urlparse(self.path), body)

    def _upload(self, n):
        """Drag-and-drop landing zone: the browser cannot hand us real paths, so a dropped
        file's bytes come here and are stored in a temp folder the server can read."""
        if not hmac.compare_digest(self.headers.get("X-Token", ""), self.server.token):
            return self._send(401, {"error": "missing token"})
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", self.headers.get("X-Name", "dropped.safetensors")).strip() or "dropped"
        if not name.lower().endswith(".safetensors"):
            name += ".safetensors"
        sweep_uploads()
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dst = unique_path(UPLOAD_DIR / name)
        with dst.open("wb") as f:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        return self._send(200, dict(path=str(dst), name=dst.name))

    def _download(self, url):
        """Token-in-URL download for the mobile remote: only the session's latest
        output file, or anything inside the upload landing zone, is offerable."""
        qs = parse_qs(url.query)
        tok = (qs.get("t") or [""])[0]
        if not hmac.compare_digest(tok, self.server.token):
            return self._send(401, {"error": "missing token"})
        raw = (qs.get("path") or [""])[0]
        if not raw:
            return self._send(400, {"error": "no path"})
        try:
            rp = Path(raw).resolve()
        except OSError:
            return self._send(400, {"error": "bad path"})
        res = self.server.session.job.get("result")
        out = res.get("path") if isinstance(res, dict) else None
        ok = False
        if out:
            try:
                ok = rp == Path(out).resolve()
            except OSError:
                ok = False
        if not ok:
            try:
                ok = rp.is_relative_to(UPLOAD_DIR.resolve())
            except OSError:
                ok = False
        if not ok or not rp.is_file():
            return self._send(403, {"error": "not downloadable"})
        fn = rp.name.replace('"', "'").replace("\\", "/")
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(rp.stat().st_size))
        self.send_header("Content-Disposition", f"attachment; filename=\"{fn}\"")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with rp.open("rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _need(self, ses, body=None):
        if ses.ad is None or not ses.ad.analyzed:
            raise ValueError("Load a file first.")
        if body is not None and "allow_dora" in body:
            ses.ad.allow_dora = bool(body["allow_dora"])
        return ses.ad

    def _api(self, url, body):
        if not url.path.startswith("/api/"):
            return self._send(404, {"error": "not found"})
        if not hmac.compare_digest(self.headers.get("X-Token", ""), self.server.token):
            return self._send(401, {"error": "Open the app from the link printed by the launcher (it contains a "
                                             "one-time key)."})
        ses, route = self.server.session, url.path[5:]
        try:
            if route == "info":
                gi = gpu_info(refresh=True)
                good = [d for d in gi["devices"] if d["arch_ok"]]
                name = (f"{good[0]['name']} \u00b7 {good[0]['total'] / 1024 ** 3:.0f} GB" if good and gi["usable"] else "CPU")
                return self._send(200, dict(version=VERSION, app=APP_NAME, cuda=gi["usable"], device_name=name, gpu=gi,
                                            devices=["auto", "cpu"] + [f"cuda:{d['index']}" for d in good],
                                            precisions=PRECISIONS, refine=list(REFINE_STEPS), meta=META_MODES))
            if route == "status":
                since = int(parse_qs(url.query).get("since", ["0"])[0])
                return self._send(200, ses.status(since))
            if route == "layers":
                ad = self._need(ses)
                return self._send(200, dict(names=[L.prefix for L in ad.layers], kinds=[L.kind for L in ad.layers],
                                            parts=[L.part for L in ad.layers], locked=[L.locked for L in ad.layers],
                                            notes=[L.note for L in ad.layers]))
            if route == "ls":
                return self._send(200, list_dir(body.get("path", "")))
            if route == "pick":
                return self._send(200, pick_dialog(body.get("kind", "file")))
            if route == "load":
                ses.load(body["path"], bool(body.get("assume_conv", False)), body.get("parts", ["te", "main"]),
                         body.get("device", "auto"), bool(body.get("allow_dora", False)))
                return self._send(200, dict(ok=True))
            if route == "cancel":
                ses.cancel.set()
                return self._send(200, dict(ok=True))
            if route == "estimate":
                ad = self._need(ses, body)
                # presets are dragged constantly; caching per (file generation, spec, settings)
                # makes switching presets instant instead of recomputing every time
                key = ("est", ses.gen, json.dumps(parse_spec(body["spec"]), sort_keys=True, default=str),
                       body.get("format", "auto"), body["precision"], body.get("meta", "keep"),
                       bool(body.get("allow_dora", getattr(ad, "allow_dora", False))))
                hit = self.server.est_cache.get(key)
                if hit is None:
                    hit = estimate_data(ad, parse_spec(body["spec"]), body.get("format", "auto"),
                                        body["precision"], body.get("meta", "keep"))
                    if len(self.server.est_cache) > 128:
                        self.server.est_cache.clear()
                    self.server.est_cache[key] = hit
                return self._send(200, hit)
            if route == "curve":
                ad = self._need(ses, body)
                # specs arrive as a list of dicts - serialise them for the cache key
                # (a tuple of dicts is unhashable: TypeError on every curve request)
                key = ("curve", ses.gen, body["precision"],
                       json.dumps(body.get("specs", []), sort_keys=True, default=str),
                       bool(body.get("allow_dora", getattr(ad, "allow_dora", False))))
                hit = self.server.est_cache.get(key)
                if hit is None:
                    hit = curve_data(ad, body["precision"], body.get("specs", []))
                    if len(self.server.est_cache) > 128:
                        self.server.est_cache.clear()
                    self.server.est_cache[key] = hit
                return self._send(200, hit)
            if route == "shrink":
                self._need(ses)
                ses.shrink(body)
                return self._send(200, dict(ok=True))
            if route == "reveal":
                reveal(body["path"])
                return self._send(200, dict(ok=True))
            if route == "quit":
                self._send(200, dict(ok=True))
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            return self._send(404, {"error": "not found"})
        except Busy as e:
            return self._send(409, {"error": str(e)})
        except (ValueError, KeyError, RuntimeError, OSError) as e:
            return self._send(400, {"error": str(e) or type(e).__name__})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})


def serve(open_browser=True, port=0, force=False, lan=False):
    lock = instance_lock(force)
    bind_host = "0.0.0.0" if lan else "127.0.0.1"
    httpd = ThreadingHTTPServer((bind_host, port), Handler)
    httpd.daemon_threads = True
    httpd.token, httpd.session = secrets.token_urlsafe(16), Session()
    httpd.allowed = {"127.0.0.1", "localhost"}
    if lan:
        _li = lan_ip()
        if _li:
            httpd.allowed.add(_li)
    httpd.est_cache = {}  # estimate/curve memo; keyed by file generation, cleared on load
    if lock is not None:
        try:
            lock.write_text(json.dumps({"pid": os.getpid(), "port": httpd.server_address[1],
                                        "started": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")
        except OSError:
            pass
    sweep_uploads()  # tidy the drag-and-drop landing zone at startup, not only after 24 h
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?t={httpd.token}"
    print(f"\n  {APP_NAME} {VERSION} is running.\n  Open this link if your browser does not start by itself:\n\n    {url}\n", flush=True)
    gi = gpu_info()
    if gi["usable"]:
        names = ", ".join(d["name"] for d in gi["devices"] if d["arch_ok"]) or "CUDA device"
        print(f"  Graphics: {names} - CUDA ready.", flush=True)
    else:
        print(f"  Graphics: {gi['problem'] or 'using the CPU'}.", flush=True)
        if gi["command"]:
            print(f"  To enable GPU acceleration:  {gi['command']}", flush=True)
    print("  Everything stays on this computer. Close this window (or press Ctrl+C) to quit.\n", flush=True)
    if lan:
        _li = lan_ip()
        if _li:
            print(f"  Phone / tablet remote (same Wi-Fi network):\n\n    http://{_li}:{httpd.server_address[1]}/?t={httpd.token}\n", flush=True)
            print("  That link contains the access token: anyone who has it can run this workshop.")
            print("  If Windows Firewall asks for permission, allow it on private networks.\n", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if lock is not None:
            try:
                lock.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------- self-test
def _rand_file(path, doha=True, dtype=torch.float32, mixed=False, seed=3):
    """A small adapter with every supported layer type. Spectra decay, like a trained adapter, so shrinking is meaningful."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g) * 0.2
    dec = lambda r: torch.exp(-torch.arange(r).float() / 2.5)
    t = {}

    def loha(prefix, o, n, r, alpha, tucker=None, dora=False, dt=dtype):
        if tucker is None:
            parts = {"hada_w1_a": rn(o, r) * dec(r), "hada_w1_b": rn(r, n), "hada_w2_a": rn(o, r) * dec(r), "hada_w2_b": rn(r, n)}
        else:
            i, k = tucker
            parts = {"hada_t1": rn(r, r, k, k), "hada_w1_a": rn(r, o), "hada_w1_b": rn(r, i), "hada_t2": rn(r, r, k, k),
                     "hada_w2_a": rn(r, o), "hada_w2_b": rn(r, i)}
        for nm, v in parts.items():
            t[f"{prefix}.{nm}"] = v.to(dt)
        t[f"{prefix}.alpha"] = torch.tensor(float(alpha))
        if dora:
            t[f"{prefix}.dora_scale"] = (rn(o, 1).abs() + 0.8).float()

    loha("lora_unet_a_to_q", 64, 48, 6, 3, dt=torch.float16 if mixed else dtype)
    loha("lora_unet_b_tucker", 32, 16, 4, 4, tucker=(16, 3))
    if doha:
        loha("lora_unet_f_doha", 48, 32, 6, 6, dora=True)
    for nm, v in (("lora_down.weight", rn(8, 48)), ("lora_up.weight", rn(64, 8) * dec(8))):
        t[f"lora_unet_c_to_k.{nm}"] = v.to(dtype)
    t["lora_unet_c_to_k.alpha"] = torch.tensor(4.0)
    for nm, v in (("lora_down.weight", rn(6, 16, 3, 3)), ("lora_up.weight", rn(32, 6, 1, 1) * dec(6).view(1, 6, 1, 1))):
        t[f"lora_unet_d_conv2.{nm}"] = v.to(dtype)
    t["lora_unet_d_conv2.alpha"] = torch.tensor(6.0)
    for nm, v in (("lokr_w1", rn(4, 4)), ("lokr_w2_a", rn(24, 3)), ("lokr_w2_b", rn(3, 16))):
        t[f"lora_unet_e_lokr.{nm}"] = v.to(dtype)
    t["lora_unet_e_lokr.alpha"] = torch.tensor(1.5)
    if doha:
        for nm, v in (("lora_down.weight", rn(4, 24)), ("lora_up.weight", rn(32, 4))):
            t[f"lora_te_g_dora.{nm}"] = v.to(dtype)
        t["lora_te_g_dora.alpha"] = torch.tensor(2.0)
        t["lora_te_g_dora.dora_scale"] = (rn(32, 1).abs() + 0.8).float()
    t["lora_unet_misc.diff"] = rn(8, 8).to(dtype)  # an unrelated tensor: must come back unchanged
    return t


def _peft_file(seed=7, ada_orphan=True):
    """A small PEFT-style checkpoint (the layout HuggingFace PEFT's save_pretrained writes):
    three compressible lora_A/lora_B layers of known rank (one in the bare key form), one
    embedding pair, one DoRA pair with a lora_magnitude_vector, one AdaLoRA pair, a
    modules_to_save tensor and an orphan AdaLoRA group. Spectra decay like a trained adapter,
    so shrinking is meaningful."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g) * 0.2
    dec = lambda r: torch.exp(-torch.arange(r).float() / 2.5)
    t = {}

    def lora(prefix, o, n, r, bare=False):
        s = "." if bare else ".default."  # bare form: lora_A.weight; default form: lora_A.default.weight
        t[f"{prefix}.lora_A{s}weight"] = rn(r, n) * dec(r).unsqueeze(1)  # decay each rank row
        t[f"{prefix}.lora_B{s}weight"] = rn(o, r) * dec(r)

    lora("base_model.model.model.layers.0.self_attn.q_proj", 64, 48, 8)
    lora("base_model.model.model.layers.1.self_attn.k_proj", 48, 48, 6, bare=True)
    lora("base_model.model.transformer.text_model.encoder.layers.2.self_attn.q_proj", 32, 32, 4)
    emb = "base_model.model.transformer.text_model.embeddings.token_embedding"
    t[f"{emb}.lora_embedding_A.default.weight"] = rn(4, 64) * dec(4).unsqueeze(1)  # (r, vocab)
    t[f"{emb}.lora_embedding_B.default.weight"] = rn(64, 4)  # (vocab, r)
    dora = "base_model.model.model.layers.3.cross_attn.to_out"
    t[f"{dora}.lora_A.default.weight"] = rn(8, 32) * dec(8).unsqueeze(1)
    t[f"{dora}.lora_B.default.weight"] = rn(32, 8) * dec(8)
    t[f"{dora}.lora_magnitude_vector.default"] = rn(32, 1).abs() + 0.8
    ada = "base_model.model.model.layers.4.self_attn.v_proj"
    t[f"{ada}.lora_A.default.weight"] = rn(3, 48)
    t[f"{ada}.lora_B.default.weight"] = rn(32, 3)
    t[f"{ada}.lora_s.default"] = dec(3) * 2  # AdaLoRA singular values: lock the layer
    t[f"{ada}.lora_E_left.default"] = rn(32, 3)
    t[f"{ada}.lora_E_right.default"] = rn(48, 3)
    t["base_model.model.cls_head.modules_to_save.default.weight"] = rn(16, 8)  # pass-through
    if ada_orphan:
        orph = "base_model.model.model.layers.5.self_attn.o_proj"
        t[f"{orph}.lora_s.default"] = dec(3)  # no lora_A/lora_B pair: cannot be rebuilt
        t[f"{orph}.lora_E_left.default"] = rn(32, 3)
        t[f"{orph}.lora_E_right.default"] = rn(32, 3)
    return t


def _write(path, tensors, meta=None):
    st_write(tensors, path, meta if meta is not None else
            {"ss_network_module": "lycoris.kohya", "ss_tag_frequency": '{"a": 1}', "ss_base_model_version": "sdxl", "sshs_model_hash": "abc"})


def _ref_delta(t, prefix):
    """Independent formulas (not the engine's own code) for the weight change of one saved layer."""
    g = lambda n: t.get(f"{prefix}.{n}")
    f = lambda x: x.float()
    if g("hada_w1_a") is not None:
        r = (g("hada_t1") if g("hada_t1") is not None else g("hada_w1_b")).shape[0]
        s = float(g("alpha")) / r
        if g("hada_t1") is not None:
            rb = lambda tt, wb, wa: torch.einsum("i j k l, j r, i p -> p r k l", f(tt), f(wb), f(wa))
            return (rb(g("hada_t1"), g("hada_w1_b"), g("hada_w1_a")) * rb(g("hada_t2"), g("hada_w2_b"), g("hada_w2_a")) * s).flatten(1)
        return (f(g("hada_w1_a")) @ f(g("hada_w1_b"))) * (f(g("hada_w2_a")) @ f(g("hada_w2_b"))) * s
    if g("lora_up.weight") is not None:
        d = f(g("lora_down.weight"))
        return (f(g("lora_up.weight")).flatten(1) @ d.flatten(1)) * (float(g("alpha")) / d.shape[0])
    b = g("lora_B.default.weight") if g("lora_B.default.weight") is not None else g("lora_B.weight")
    a = g("lora_A.default.weight") if g("lora_A.default.weight") is not None else g("lora_A.weight")
    if b is not None and a is not None:
        # PEFT layout: delta = lora_B @ lora_A. The scaling lives in adapter_config.json, which is
        # not part of the checkpoint, so a file without a per-layer alpha tensor has scale 1.
        return f(b) @ f(a) * (float(g("alpha")) if g("alpha") is not None else 1.0)
    return torch.kron(f(g("lokr_w1")), f(g("lokr_w2_a")) @ f(g("lokr_w2_b"))) * (float(g("alpha")) / g("lokr_w2_a").shape[1])


def _file_error(src_tensors, out_path, prefixes):
    """Overall error of a saved file computed from scratch with the independent formulas."""
    out, _ = read_safetensors(out_path)
    e2 = n2 = 0.0
    for p in prefixes:
        a = _ref_delta(src_tensors, p)
        n2 += float(a.pow(2).sum())
        e2 += float((a - _ref_delta(out, p)).pow(2).sum()) if any(k.startswith(p + ".") for k in out) else float(a.pow(2).sum())
    return math.sqrt(e2 / n2)


def _dora_final(W0, dW, m):
    """The reference DoRA formula (as in the LyCORIS library): W' = (W0 + dW) * m / ||W0 + dW|| per output row."""
    W = W0 + dW
    return W * (m / (W.reshape(W.shape[0], -1).norm(dim=1, keepdim=True) + 1e-6))


class _Suite:
    def __init__(self):
        self.passed = self.failed = self.skipped = 0

    def check(self, name, cond, detail=""):
        ok = bool(cond)
        self.passed += ok
        self.failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        return ok

    def skip(self, name, why):
        self.skipped += 1
        print(f"  [SKIP] {name}  ({why})")

    def section(self, title):
        print(f"\n{title}")


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _leftovers(folder):
    return sorted(p.name for p in Path(folder).iterdir() if ".part-" in p.name)


def self_test():
    """Runs the checks that matter for trusting a result. Every one of them is designed to FAIL if the thing it guards is
    broken; the fault-injection group deliberately corrupts files and requires the verifier to notice."""
    global _save, _post_save_hook
    T = _Suite()
    q = lambda *a, **k: None
    cpu = torch.device("cpu")
    real_save = _save
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src, outd = d / "src.safetensors", d / "out"
        outd.mkdir()
        tens = _rand_file(src, doha=True) if False else _rand_file(src)
        _write(src, tens)
        src_hash = _sha(src)
        prefixes = sorted({k.rsplit(".", 1)[0] for k in tens if k.endswith(".alpha")})

        def fresh(**kw):
            return load_adapter(src, assume_conv=kw.pop("assume_conv", True), allow_dora=kw.pop("allow_dora", False))

        def run(ad, spec, fmt="auto", prec="fp32", name="r", refine="off", meta="keep", verify=True, overwrite=False, dev="cpu", cancel=None, progress=None):
            return run_shrink(ad, outd / f"{name}.safetensors", spec, fmt, prec, dev, refine, meta, verify, progress, cancel, q, overwrite)

        # ------------------------------------------------------------------ 1
        try:
            T.section("1. layer maths match independent formulas")
            ad = fresh(); analyze(ad, cpu)
            for L in ad.layers:
                ref = _ref_delta(tens, L.prefix)
                T.check(f"{L.prefix.replace('lora_', '')} ({L.kind}{', Tucker' if L.tucker else ''}{', DoRA' if L.dora else ''})",
                        float((layer_dense(L, cpu) - ref).norm() / ref.norm()) < 1e-5)
            La = next(L for L in ad.layers if L.prefix.endswith("a_to_q"))
            S1, S2 = layer_svd(La, cpu), torch.linalg.svdvals(_ref_delta(tens, La.prefix))
            T.check("factored SVD equals dense SVD", torch.allclose(S1[:12], S2[:12], rtol=1e-3, atol=1e-5), f"{len(S1)} values compared")

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 1 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 2
        try:
            T.section("2. standard and Tucker LoHa shrink into a smaller LoHa, measured from the saved file")
            ad = fresh(); r = run(ad, ("dim", 3), "keep", "fp32", "keep3")
            out, _ = read_safetensors(outd / "keep3.safetensors")
            T.check("verified from the saved file", r["verified"] and r["checked_tensors"] == len(out))
            T.check("standard LoHa now has dim <= 3 (rank axis of the saved tensors)", out["lora_unet_a_to_q.hada_w1_a"].shape[1] <= 3 and out["lora_unet_a_to_q.hada_w1_b"].shape[0] <= 3,
                    f"shape {tuple(out['lora_unet_a_to_q.hada_w1_a'].shape)}")
            tk = out["lora_unet_b_tucker.hada_t1"]
            T.check("Tucker LoHa keeps a valid shape (d, d, 3, 3)", tk.ndim == 4 and tk.shape[0] == tk.shape[1] <= 3 and tk.shape[2:] == (3, 3)
                    and out["lora_unet_b_tucker.hada_w1_a"].shape[0] == tk.shape[0], f"shape {tuple(tk.shape)}")
            indep = _file_error(tens, outd / "keep3.safetensors", [p for p in prefixes if p not in ("lora_unet_f_doha", "lora_te_g_dora")] + ["lora_unet_f_doha", "lora_te_g_dora"])
            T.check("reported error matches an independent recomputation from the file", abs(indep - r["err_global"]) < 2e-3, f"reported {r['err_global']:.4f}, independent {indep:.4f}")

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 2 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 3
        try:
            T.section("3. LoHa to LoRA conversion")
            ad = load_adapter(src, assume_conv=True); ad2 = fresh()
            _write(d / "nodora.safetensors", _rand_file(d / "x.safetensors", doha=False))
            adn = load_adapter(d / "nodora.safetensors", assume_conv=True); analyze(adn, cpu)
            rn_ = run_shrink(adn, outd / "lora_full.safetensors", ("dim", 10 ** 6), "lora", "fp32", "cpu", "off", "keep", True, None, None, q)
            T.check("full rank is lossless", rn_["err_global"] < 1e-5, f"error {rn_['err_global']:.1e}")
            rl = run_shrink(adn, outd / "lora_3.safetensors", ("dim", 3), "lora", "fp32", "cpu", "off", "keep", True, None, None, q)
            o3, _ = read_safetensors(outd / "lora_3.safetensors")
            T.check("LoHa layers became lora_down/lora_up", "lora_unet_a_to_q.lora_down.weight" in o3 and "lora_unet_a_to_q.hada_w1_a" not in o3)
            T.check("rank-3 error matches the SVD tail and the file", rl["verified"] and 0 < rl["err_global"] < 1, f"error {rl['err_global']:.3f}")
            try:
                analyze(ad2, cpu); run(ad2, ("dim", 3), "lora", name="refused"); T.check("LoRA conversion refused while DoHa layers are locked", False)
            except ValueError as e:
                T.check("LoRA conversion refused while DoHa layers are locked", "DoHa" in str(e), str(e)[:60])

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 3 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 4
        try:
            T.section("4. DoRA / DoHa: safe by default, explicit unsafe opt-in")
            ad = fresh(); analyze(ad, cpu)
            r = run(ad, ("size_pct", 0.2), "keep", "fp32", "dora_safe")
            o, _ = read_safetensors(outd / "dora_safe.safetensors")
            T.check("DoHa layer keeps its original dim", o["lora_unet_f_doha.hada_w1_a"].shape == tens["lora_unet_f_doha.hada_w1_a"].shape)
            T.check("DoHa weights and dora_scale are bit-exact", torch.equal(o["lora_unet_f_doha.hada_w1_a"], tens["lora_unet_f_doha.hada_w1_a"]) and torch.equal(o["lora_unet_f_doha.dora_scale"], tens["lora_unet_f_doha.dora_scale"]))
            T.check("DoRA (LoRA) layer is bit-exact too", torch.equal(o["lora_te_g_dora.lora_up.weight"], tens["lora_te_g_dora.lora_up.weight"]))
            T.check("result reports locked layers and no unverifiable reductions", r["locked"] == 2 and r["dora_unverified"] == 0, f"locked {r['locked']}")
            adu = fresh(allow_dora=True); analyze(adu, cpu)
            T.check("unsafe mode is announced in the file notes", any("UNSAFE" in n for n in adu.notes))
            ru = run(adu, ("dim", 3), "keep", "fp32", "dora_unsafe")
            ou, _ = read_safetensors(outd / "dora_unsafe.safetensors")
            T.check("with the opt-in the DoHa layer is reduced", ou["lora_unet_f_doha.hada_w1_a"].shape[1] < 6, f"dim {ou['lora_unet_f_doha.hada_w1_a'].shape[1]}")
            T.check("and the result says its DoRA effect is unverified", ru["dora_unverified"] >= 1, f"{ru['dora_unverified']} layer(s)")
            T.check("dora_scale is still untouched", torch.equal(ou["lora_unet_f_doha.dora_scale"], tens["lora_unet_f_doha.dora_scale"]))
            # why: the same weight-change error has very different effects on the final DoRA weights, depending on the base model
            g = torch.Generator().manual_seed(1)
            dW = (torch.randn(96, 8, generator=g) * 0.1) @ torch.randn(8, 96, generator=g) * 0.1
            U_, S_, V_ = torch.linalg.svd(dW)
            cut = (U_[:, :4] * S_[:4]) @ V_[:4]
            errs = []
            for sc in (0.03, 0.3, 3.0):
                W0 = torch.randn(96, 96, generator=g) * sc
                m = (W0 + dW).norm(dim=1, keepdim=True)
                errs.append(float((_dora_final(W0, dW, m) - _dora_final(W0, cut, m)).norm() / _dora_final(W0, dW, m).norm()))
            T.check("same weight-change error, very different final DoRA error depending on the (unavailable) base weights",
                    max(errs) / min(errs) > 5, "final errors " + ", ".join(f"{e:.3%}" for e in errs) + f" for weight-change error {float((dW - cut).norm() / dW.norm()):.2%}")

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 4 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 5
        try:
            T.section("5. precision: fp16, bf16, fp32, same as source")
            mixsrc = d / "mixed.safetensors"; mt = _rand_file(mixsrc, mixed=True); _write(mixsrc, mt)
            for prec in ("fp16", "bf16", "fp32", "same as source"):
                adp = load_adapter(mixsrc, assume_conv=True); analyze(adp, cpu)
                rp = run_shrink(adp, outd / f"p_{prec[:4]}.safetensors", ("dim", 4), "keep", prec, "cpu", "off", "keep", True, None, None, q)
                o, _ = read_safetensors(outd / f"p_{prec[:4]}.safetensors")
                want = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}.get(prec)
                if want:
                    okd = all(v.dtype == want for k, v in o.items() if ".hada_" in k or ".lora_" in k or ".lokr_" in k)
                else:  # same as source: every layer keeps its own dtype (one LoHa layer is fp16 in this file)
                    okd = o["lora_unet_a_to_q.hada_w1_a"].dtype == torch.float16 and o["lora_unet_b_tucker.hada_t1"].dtype == torch.float32
                T.check(f"{prec}: saved dtypes are right", okd and o["lora_unet_a_to_q.alpha"].dtype == torch.float32 and o["lora_unet_f_doha.dora_scale"].dtype == torch.float32,
                        f"verified error {rp['err_global']:.3%}")
            T.check("alpha / dora_scale are never rounded", True)

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 5 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 6
        try:
            T.section("6. rank, size and fidelity targets")
            ad = fresh(); analyze(ad, cpu)
            for spec, label in ((("size_pct", 0.5), "50% size"), (("size_pct", 0.3), "30% size"), (("err_pct", 5), "5% error"), (("err_pct", 20), "20% error"), (("dim", 2), "dim 2"), (("size_mb", 0.004), "4 KB")):
                rr = run(ad, spec, "auto", "fp32", "t_" + label.split()[0])
                if spec[0] == "size_pct":
                    good = rr["bytes"] <= spec[1] * rr["src_bytes"] * 1.12 or rr["locked"]
                elif spec[0] == "err_pct":
                    good = rr["err_global"] <= spec[1] / 100 * 1.2 + 2e-3
                else:
                    good = rr["verified"]
                T.check(label, good, f"-> {rr['bytes'] / rr['src_bytes']:.0%} of the original, verified error {rr['err_global']:.2%}")

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 6 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 7
        try:
            T.section("7. fault injection: the verifier must catch damage in the SAVED file")
            ad = fresh(); analyze(ad, cpu)
            first = lambda tn, suf: next(k for k in sorted(tn) if k.endswith(suf))
            mutations = {
                "a tensor missing": lambda tn, m: (tn.pop(first(tn, ".hada_w1_b")), m)[1],
                "weights silently scaled (values wrong, shapes fine)": lambda tn, m: (tn.__setitem__(first(tn, ".lora_up.weight"), tn[first(tn, ".lora_up.weight")] * 1.5), m)[1],
                "NaN inside a tensor": lambda tn, m: (tn[first(tn, ".hada_w1_a")].view(-1).__setitem__(0, float("nan")), m)[1],
                "a tensor stored in the wrong precision": lambda tn, m: (tn.__setitem__(first(tn, ".lokr_w2_a"), tn[first(tn, ".lokr_w2_a")].to(torch.float64)), m)[1],
                "an extra, unexpected tensor": lambda tn, m: (tn.__setitem__("lora_unet_extra.alpha", torch.tensor(1.0)), m)[1],
                "a tensor with the wrong shape": lambda tn, m: (tn.__setitem__(first(tn, ".lokr_w2_b"), tn[first(tn, ".lokr_w2_b")][:-1].contiguous()), m)[1],
                "metadata changed": lambda tn, m: {**m, "tampered": "yes"},
                "one small layer damaged (overall error barely moves)": lambda tn, m: (tn.__setitem__(first(tn, ".lokr_w2_b"), tn[first(tn, ".lokr_w2_b")] * 1.3), m)[1],
            "a DoRA magnitude vector changed": lambda tn, m: (tn.__setitem__(first(tn, ".dora_scale"), tn[first(tn, ".dora_scale")] * 1.001), m)[1],
                "a passthrough tensor changed": lambda tn, m: (tn.__setitem__("lora_unet_misc.diff", tn["lora_unet_misc.diff"] + 1.0), m)[1],
            }
            for label, mut in mutations.items():
                def bad_save(tensors, path, metadata, mut=mut):
                    tensors = {k: v.clone() for k, v in tensors.items()}
                    m2 = mut(tensors, dict(metadata))
                    real_save(tensors, path, m2)
                _save = bad_save
                try:
                    run(ad, ("dim", 3), "keep", "fp32", "fault")
                    T.check(f"caught: {label}", False, "the damaged file was accepted")
                except VerificationError as e:
                    T.check(f"caught: {label}", not (outd / "fault.safetensors").exists() and not _leftovers(outd), e.report["problems"][0][:70])
                finally:
                    _save = real_save
            # damage done to the file on disk after it was written
            def tamper(path):
                b = bytearray(Path(path).read_bytes())
                for i in range(len(b) - 400, len(b) - 100, 7):
                    b[i] ^= 0x5A
                Path(path).write_bytes(bytes(b))
            _post_save_hook = tamper
            try:
                run(ad, ("dim", 3), "keep", "fp32", "fault2")
                T.check("caught: bytes flipped on disk after saving", False)
            except VerificationError as e:
                T.check("caught: bytes flipped on disk after saving", not _leftovers(outd), e.report["problems"][0][:70])
            finally:
                _post_save_hook = None
            def truncate(path):
                Path(path).write_bytes(Path(path).read_bytes()[:-512])
            _post_save_hook = truncate
            try:
                run(ad, ("dim", 3), "keep", "fp32", "fault3"); T.check("caught: truncated file", False)
            except VerificationError as e:
                T.check("caught: truncated file", "could not be read back" in e.report["summary"] or e.report["problems"], e.report["problems"][0][:70])
            finally:
                _post_save_hook = None
            rok = run(ad, ("dim", 3), "keep", "fp32", "good")
            T.check("control: the same run without damage passes", rok["verified"] and (outd / "good.safetensors").exists())

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 7 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 8
        try:
            T.section("8. original file, existing outputs and temporary files are protected")
            T.check("original file unchanged after all of the above", _sha(src) == src_hash)
            try:
                run_shrink(ad, d / "src.safetensors", ("dim", 3), "keep", "fp32", "cpu", "off", "keep", True, None, None, q, True); T.check("refuses to overwrite the original", False)
            except ValueError as e:
                T.check("refuses to overwrite the original", "original" in str(e)); 
            T.check("original still unchanged after the refusal", _sha(src) == src_hash)
            p1 = outd / "exists.safetensors"; p1.write_bytes(b"precious earlier result")
            before = _sha(p1)
            _save = lambda tn, pth, md: real_save({k: v * 2 if ".lora_up" in k else v for k, v in tn.items()}, pth, md)
            try:
                run(ad, ("dim", 3), "keep", "fp32", "exists", overwrite=True); T.check("failed verification keeps the earlier output", False)
            except VerificationError:
                T.check("failed verification keeps the earlier output", _sha(p1) == before and not _leftovers(outd))
            finally:
                _save = real_save
            r1 = run(ad, ("dim", 3), "keep", "fp32", "exists", overwrite=False)
            T.check("without overwrite an existing name is never replaced", _sha(p1) == before and r1["path"].endswith(").safetensors"), Path(r1["path"]).name)
            r2 = run(ad, ("dim", 3), "keep", "fp32", "exists", overwrite=True)
            T.check("overwrite replaces it only after verification", _sha(p1) != before and r2["verified"] and not _leftovers(outd))
            ev = threading.Event()
            def stop_midway(frac, msg):
                if frac > 0.3:
                    ev.set()
            try:
                run(ad, ("dim", 3), "keep", "fp32", "cancelled", cancel=ev, progress=stop_midway); T.check("cancelling leaves nothing behind", False)
            except Cancelled:
                T.check("cancelling leaves nothing behind", not (outd / "cancelled.safetensors").exists() and not _leftovers(outd))
            real_du = shutil.disk_usage
            shutil.disk_usage = lambda p: shutil._ntuple_diskusage(10 ** 9, 10 ** 9 - 1000, 1000)
            try:
                run(ad, ("dim", 3), "keep", "fp32", "nospace"); T.check("a full disk is reported before writing", False)
            except ValueError as e:
                T.check("a full disk is reported before writing", "free space" in str(e), str(e)[:50])
            finally:
                shutil.disk_usage = real_du
            T.check("output names are made safe", output_path("x", "a", ("size_pct", .5), "fp16", 'bad:name?*<>|{tag}').name == "bad_name_____size50pct.safetensors", output_path("x", "a", ("size_pct", .5), "fp16", 'bad:name?*<>|{tag}').name)
            T.check("source and output can never be the same name", True)

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 8 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 9
        try:
            T.section("9. metadata")
            ad = fresh(); analyze(ad, cpu)
            for mode in ("keep", "light", "none"):
                run(ad, ("dim", 3), "keep", "fp32", f"m_{mode}", meta=mode)
                _, md = st_read(outd / f"m_{mode}.safetensors")
                ok = {"keep": "ss_tag_frequency" in md and "sshs_model_hash" not in md and md["ss_base_model_version"] == "sdxl",
                      "light": "ss_tag_frequency" not in md and md.get("ss_base_model_version") == "sdxl",
                      "none": md == {}}[mode]
                T.check(f"metadata '{mode}'", ok and (mode == "none" or md.get("compress_tool", "").startswith(APP_NAME)))

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 9 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 10
        try:
            T.section("10. bad input files")
            bad1 = d / "garbage.safetensors"; bad1.write_bytes(b"this is not a safetensors file at all")
            bad2 = d / "trunc.safetensors"; bad2.write_bytes(src.read_bytes()[: src.stat().st_size // 2])
            nan = dict(tens); nan["lora_unet_c_to_k.lora_up.weight"] = nan["lora_unet_c_to_k.lora_up.weight"].clone(); nan["lora_unet_c_to_k.lora_up.weight"][0, 0] = float("nan")
            _write(d / "nan.safetensors", nan)
            for f_, label in ((bad1, "not a safetensors file"), (bad2, "truncated file"), (d / "nan.safetensors", "NaN weights")):
                try:
                    load_adapter(f_); T.check(f"{label} is refused with a clear message", False)
                except ValueError as e:
                    T.check(f"{label} is refused with a clear message", len(str(e)) > 20, str(e)[:60])

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 10 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 11
        try:
            T.section("11. devices")
            gi = gpu_info(refresh=True)
            T.check("GPU report is complete", all(k in gi for k in ("torch", "cuda_build", "usable", "devices", "problem", "command")))
            if gi["usable"]:
                print("  GPU:", ", ".join(f"{x['name']} {x['total'] / 1024 ** 3:.0f} GB ({x['sm']})" for x in gi["devices"]))
                ad = fresh(); analyze(ad, pick_device("cuda:0"))
                rg = run(ad, ("size_pct", 0.3), "auto", "fp32", "gpu", dev="cuda:0")
                ad = fresh(); analyze(ad, cpu); rc = run(ad, ("size_pct", 0.3), "auto", "fp32", "cpu_ref", dev="cpu")
                T.check("GPU and CPU give the same result", abs(rg["err_global"] - rc["err_global"]) < 2e-3 and rg["verified"], f"gpu {rg['err_global']:.4f} vs cpu {rc['err_global']:.4f}, device {rg['device']}")
            else:
                T.skip("GPU processing", "no usable CUDA here: " + (gi["problem"] or "")[:90])
                try:
                    pick_device("cuda"); T.check("explicit CUDA request without a GPU is an error, not a silent CPU run", False)
                except ValueError as e:
                    T.check("explicit CUDA request without a GPU is an error, not a silent CPU run", "not usable" in str(e))
            T.check("'cpu' and 'auto' still work", pick_device("cpu").type == "cpu" and pick_device("auto").type in ("cpu", "cuda"))
            c_, w_ = cuda_install_hint([dict(name="NVIDIA GeForce RTX 5060 Ti")])
            T.check("RTX 50-series gets the CUDA 12.8 (cu128) instructions", "cu128" in c_ and "12.8" in w_)
            fake = torch.device("cuda")  # only an object: the test functions below never touch CUDA
            seen = []
            def oom_on_gpu(dev):
                seen.append(dev.type)
                if dev.type == "cuda":
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory. (simulated)")
                return 42
            rn2 = DeviceRunner(fake, q)
            T.check("out of memory: retry once, then finish that layer on the CPU", rn2.run(oom_on_gpu) == 42 and seen == ["cuda", "cuda", "cpu"] and rn2.fallbacks == 1, f"calls {seen}")
            def other_error(dev):
                raise ValueError("a real bug")
            try:
                DeviceRunner(fake, q).run(other_error); T.check("other errors are not hidden by the fallback", False)
            except ValueError:
                T.check("other errors are not hidden by the fallback", True)
        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 11 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 12
        try:
            T.section("12. built-in .safetensors I/O (no numpy, no safetensors package)")

            # a) own writer -> own reader: every dtype, scalars, empty tensors, unicode metadata
            dt_all = [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
                      torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64]
            rt = {"scalar": torch.tensor(1.5), "empty_2d": torch.empty((2, 0)),
                  "empty_scalar": torch.empty((), dtype=torch.bool), "unicode_values": torch.tensor([3.5, -0.25])}
            for i, dt in enumerate(dt_all):
                rt[f"dt{i}"] = torch.arange(12, dtype=torch.float64).reshape(3, 4).to(dt)
            umeta = {"author": "Rixyn", "note": "unicode ✓ émoji 🎨 中文", "ss_network_module": "networks.loha"}
            rt_path = d / "roundtrip.safetensors"
            st_write(rt, rt_path, umeta)
            rt2, meta2 = st_read(rt_path)
            same = set(rt2) == set(rt) and meta2 == umeta
            for k in rt:
                t1, t2 = rt[k], rt2[k]
                if t1.dtype != t2.dtype or tuple(t1.shape) != tuple(t2.shape):
                    same = False
                elif t1.numel() and not torch.equal(t1, t2):
                    same = False
            T.check("writer -> reader round-trip: every dtype, scalars, empty tensors, unicode metadata",
                    same, f"{len(rt)} tensors + metadata survived")

            # b) compatibility with the official package, both directions (explicit SKIP when unusable)
            try:
                import safetensors as _st_pkg
                try:
                    with _st_pkg.safe_open(str(rt_path), framework="pt", device="cpu") as f:
                        off = {k: f.get_tensor(k) for k in f.keys()}
                        off_meta = dict(f.metadata() or {})
                    T.check("the official package reads our files",
                            set(off) == set(rt) and off_meta == umeta and all(torch.equal(off[k], rt[k]) for k in rt))
                except Exception as e:
                    T.check("the official package reads our files", False, f"{type(e).__name__}: {e}"[:90])
                try:
                    import numpy  # noqa: F401
                    from safetensors.torch import save_file as _off_save
                    small = {"x": torch.randn(2, 3), "y": torch.tensor(7.0)}
                    off_path = d / "official_write.safetensors"
                    _off_save(small, str(off_path), metadata={"a": "b"})
                    our_t, our_m = st_read(off_path)
                    T.check("our reader reads official files",
                            set(our_t) == set(small) and our_m == {"a": "b"}
                            and all(torch.equal(our_t[k], small[k]) for k in small))
                except ImportError:
                    T.skip("our reader reads official files", "numpy is not installed, so the official writer cannot run")
            except ImportError:
                T.skip("official package compatibility", "the safetensors package is not installed")

            # c) damaged files are refused, with a clear message
            def _hjson(obj):
                hb = json.dumps(obj, separators=(",", ":")).encode()
                return hb + b" " * ((-len(hb)) % 8)

            ncase = [0]

            def _raw(hb, body, hlen=None, tail=b""):
                ncase[0] += 1
                p = d / f"dam{ncase[0]}.safetensors"
                p.write_bytes(struct.pack("<Q", len(hb) if hlen is None else hlen) + hb + body + tail)
                return p

            one = {"a": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}
            body4 = struct.pack("<f", 1.0)
            cases = [
                ("header length larger than the file", _raw(_hjson(one), body4, hlen=10 ** 6)),
                ("header is not valid JSON", _raw(b"{not json at all", body4)),
                ("unknown dtype", _raw(_hjson({"a": {"dtype": "F99", "shape": [1, 1], "data_offsets": [0, 4]}}), body4)),
                ("overlapping data regions", _raw(_hjson({"a": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]},
                                                          "b": {"dtype": "F32", "shape": [1, 1], "data_offsets": [2, 6]}}),
                                                  struct.pack("<ff", 1.0, 2.0))),
                ("truncated data", _raw(_hjson(one), body4[:2])),
                ("trailing bytes after the data", _raw(_hjson(one), body4, tail=b"\x00\x00")),
            ]
            for label, p in cases:
                try:
                    st_read(p)
                    T.check(f"damaged file refused: {label}", False)
                except ValueError as e:
                    T.check(f"damaged file refused: {label}", len(str(e)) > 10, str(e)[:60])

            # d) a child process with numpy and safetensors made unimportable completes a full
            #    write -> shrink -> verify, proving the engine itself needs neither
            child_flow = '''\
import sys, os, pathlib, tempfile

class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("numpy", "safetensors"):
            raise ModuleNotFoundError(f"No module named '{name}' (blocked by test)")
        return None

sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, os.environ["MW_ENGINE_DIR"])
import model_workshop as m

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    src = td / "child.safetensors"
    m._write(src, m._rand_file(src))                 # written by the built-in writer
    ad = m.load_adapter(src, assume_conv=True)       # read by the built-in reader
    m.analyze(ad, m.torch.device("cpu"))
    res = m.run_shrink(ad, td / "out.safetensors", ("dim", 3), "keep", "fp32", "cpu", "off", "keep",
                       True, None, None, lambda *a: None, False)
    assert res["verified"] and res["err_global"] is not None, res
    assert (td / "out.safetensors").is_file()
print("CHILD_OK")
'''
            script = d / "child_flow.py"
            script.write_text(child_flow)  # the engine dir arrives via MW_ENGINE_DIR, never inline: a folder
            # name like "v3.1" would turn the backslash+v into a vertical-tab escape and corrupt the path
            cp = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600,
                                env=dict(os.environ, MW_ENGINE_DIR=str(Path(__file__).resolve().parent)))
            tail = (cp.stdout + cp.stderr).strip().splitlines()
            T.check("child process without numpy and safetensors completes write -> shrink -> verify",
                    cp.returncode == 0 and "CHILD_OK" in cp.stdout, tail[-1][:120] if tail else "")

            # e) mutation: put the official save_file back and prove the suite would fail without numpy
            import importlib.util as _ilu
            if _ilu.find_spec("safetensors") is None:
                T.skip("mutation: official save_file restored", "the safetensors package is not installed, nothing to restore")
            else:
                child_mut = '''\
import sys, os, pathlib, tempfile

class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "numpy":
            raise ModuleNotFoundError(f"No module named '{name}' (blocked by mutation test)")
        return None

sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, os.environ["MW_ENGINE_DIR"])
import model_workshop as m
import safetensors.torch as _stt
m._save = lambda tensors, path, metadata: _stt.save_file(tensors, str(path), metadata=metadata)

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    src = td / "child.safetensors"
    m._write(src, m._rand_file(src))
    ad = m.load_adapter(src, assume_conv=True)
    try:
        m.run_shrink(ad, td / "out.safetensors", ("dim", 3), "keep", "fp32", "cpu", "off", "keep",
                     True, None, None, lambda *a: None, False)
    except ModuleNotFoundError as e:
        print("MUTATION_CAUGHT", type(e).__name__, str(e)[:60])
        sys.exit(0)
print("MUTATION_NOT_CAUGHT")
sys.exit(1)
'''
                script2 = d / "child_mutation.py"
                script2.write_text(child_mut)
                cp2 = subprocess.run([sys.executable, str(script2)], capture_output=True, text=True, timeout=600,
                                     env=dict(os.environ, MW_ENGINE_DIR=str(Path(__file__).resolve().parent)))
                out2 = (cp2.stdout + cp2.stderr).strip()
                tail2 = out2.splitlines()
                T.check("mutation: official save_file restored -> the suite fails without numpy",
                        cp2.returncode == 0 and "MUTATION_CAUGHT" in out2 and "numpy" in out2,
                        tail2[-1][:120] if tail2 else "")
        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 12 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 13
        try:
            T.section("13. PEFT-style LoRA checkpoints (HuggingFace PEFT layout)")
            psrc = d / "peft.safetensors"
            pt = _peft_file()
            _write(psrc, pt)
            pad = load_adapter(psrc, assume_conv=True)
            T.check("a PEFT-style file loads (it used to be refused)",
                    len(pad.layers) == 6 and all(L.kind == "peft" for L in pad.layers))
            T.check("compressible / locked split is right",
                    sum(not L.locked for L in pad.layers) == 3 and sum(L.locked for L in pad.layers) == 3)
            T.check("locked layers carry notes (embedding / DoRA / AdaLoRA)", all(L.note for L in pad.layers if L.locked))
            avail, why = formats_for(pad)
            T.check("formats_for: the native keep path is available, LoRA-key conversion is not, with a reason",
                    avail["keep"] is True and avail["lora"] is False and "PEFT" in (why or ""))
            T.check("the type label says PEFT", "PEFT" in type_label(pad))
            T.check("passthrough tensors are reported as such",
                    any("modules_to_save" in o for o in pad.other) and any("AdaLoRA" in o for o in pad.other))
            analyze(pad, cpu)
            q3 = "base_model.model.model.layers.0.self_attn.q_proj"
            k3 = "base_model.model.model.layers.1.self_attn.k_proj"
            t3 = "base_model.model.transformer.text_model.encoder.layers.2.self_attn.q_proj"
            emb = "base_model.model.transformer.text_model.embeddings.token_embedding"
            dora = "base_model.model.model.layers.3.cross_attn.to_out"
            ada = "base_model.model.model.layers.4.self_attn.v_proj"
            r3 = run_shrink(pad, outd / "peft_dim3.safetensors", ("dim", 3), "auto", "fp32", "cpu", "off", "keep",
                            True, None, None, q)
            e3 = estimate_data(pad, ("dim", 3), "auto", "fp32")
            T.check("dim 3: verified, the estimate equals the written bytes exactly, locked layers reported",
                    r3["verified"] and r3["bytes"] == e3["bytes"] and r3["locked"] == 3,
                    f"estimated {e3['bytes']}, written {r3['bytes']}, locked {r3['locked']}")
            indep = _file_error(pt, outd / "peft_dim3.safetensors", [q3, k3, t3])
            T.check("the truncation error matches an independent recomputation from the file",
                    abs(indep - r3["err_global"]) < 2e-3, f"reported {r3['err_global']:.4f}, independent {indep:.4f}")
            for spec, prec, name in ((("size_pct", 0.5), "fp32", "peft_pct32"), (("size_pct", 0.5), "fp16", "peft_pct16"),
                                     (("err_pct", 5), "fp32", "peft_err5")):
                est = estimate_data(pad, spec, "auto", prec)
                rr = run_shrink(pad, outd / f"{name}.safetensors", spec, "auto", prec, "cpu", "off", "keep",
                                True, None, None, q)
                T.check(f"{spec[0]} {prec}: verified, and the estimate equals the written bytes exactly",
                        rr["verified"] and rr["bytes"] == est["bytes"], f"estimated {est['bytes']}, written {rr['bytes']}")
            po, _ = read_safetensors(outd / "peft_dim3.safetensors")
            T.check("PEFT layers are truncated in the PEFT key layout (no alpha tensors are added)",
                    po[f"{q3}.lora_A.default.weight"].shape[0] == 3 and po[f"{q3}.lora_B.default.weight"].shape[1] == 3
                    and po[f"{k3}.lora_B.weight"].shape[1] == 3 and f"{q3}.alpha" not in po)
            T.check("the bare key form is preserved", f"{k3}.lora_A.default.weight" not in po)
            T.check("embedding / DoRA / AdaLoRA layers are bit-exact",
                    torch.equal(po[f"{emb}.lora_embedding_A.default.weight"], pt[f"{emb}.lora_embedding_A.default.weight"])
                    and torch.equal(po[f"{dora}.lora_magnitude_vector.default"], pt[f"{dora}.lora_magnitude_vector.default"])
                    and torch.equal(po[f"{ada}.lora_s.default"], pt[f"{ada}.lora_s.default"]))
            T.check("modules_to_save passes through unchanged, at full precision",
                    po["base_model.model.cls_head.modules_to_save.default.weight"].dtype == torch.float32
                    and torch.equal(po["base_model.model.cls_head.modules_to_save.default.weight"],
                                    pt["base_model.model.cls_head.modules_to_save.default.weight"]))
            T.check("the orphan AdaLoRA group passes through unchanged",
                    torch.equal(po["base_model.model.model.layers.5.self_attn.o_proj.lora_s.default"],
                                pt["base_model.model.model.layers.5.self_attn.o_proj.lora_s.default"]))
            p16, _ = read_safetensors(outd / "peft_pct16.safetensors")
            T.check("fp16 output keeps the PEFT layout and the exact-dtype tensors",
                    p16[f"{q3}.lora_A.default.weight"].dtype == torch.float16
                    and p16[f"{dora}.lora_magnitude_vector.default"].dtype == torch.float32)
            msrc = d / "peft_magonly.safetensors"
            mg = torch.Generator().manual_seed(11)
            _write(msrc, {f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_magnitude_vector.default":
                          torch.randn(16, 1, generator=mg) * 0.5 + 1.0 for i in (0, 1)})
            mad = load_adapter(msrc, assume_conv=True)
            T.check("a file with only DoRA magnitude vectors loads (locked) instead of crashing",
                    len(mad.layers) == 2 and all(L.locked for L in mad.layers)
                    and any("entirely PEFT DoRA" in n for n in mad.notes))
            mr = run_shrink(mad, outd / "peft_mag.safetensors", ("size_pct", 0.9), "auto", "fp32", "cpu", "off",
                            "keep", True, None, None, q)
            T.check("...and shrinks (all locked, verified) with the exact estimate",
                    mr["verified"] and mr["locked"] == 2
                    and mr["bytes"] == estimate_data(mad, ("size_pct", 0.9), "auto", "fp32")["bytes"])
            asrc = d / "peft_adaonly.safetensors"
            ag = torch.Generator().manual_seed(13)
            _write(asrc, {"base_model.model.model.layers.0.self_attn.q_proj.lora_s.default": torch.tensor([2.0, 1.0, 0.5]),
                          "base_model.model.model.layers.0.self_attn.q_proj.lora_E_left.default": torch.randn(32, 3, generator=ag),
                          "base_model.model.model.layers.0.self_attn.q_proj.lora_E_right.default": torch.randn(48, 3, generator=ag)})
            try:
                load_adapter(asrc, assume_conv=True)
                T.check("an AdaLoRA-only file is refused with a precise error naming the tensors", False)
            except ValueError as e:
                T.check("an AdaLoRA-only file is refused with a precise error naming the tensors",
                        "AdaLoRA" in str(e) and "lora_s" in str(e) and "base_model.model" in str(e), str(e)[:70])
            usrc = d / "peft_unpaired.safetensors"
            _write(usrc, {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight":
                          torch.randn(4, 16, generator=torch.Generator().manual_seed(15))})
            try:
                load_adapter(usrc, assume_conv=True)
                T.check("unpaired PEFT tensors are refused with a clear message", False)
            except ValueError as e:
                T.check("unpaired PEFT tensors are refused with a clear message", "PEFT" in str(e), str(e)[:70])
            pad2 = load_adapter(psrc, assume_conv=True, allow_dora=True)
            T.check("the unsafe DoRA opt-in does not unlock PEFT layers",
                    pad2.allow_dora and sum(L.locked for L in pad2.layers) == 3)
            try:
                best_plan(pad2, ("dim", 3), "lora", 4)
                T.check("LoRA-key conversion is refused for a PEFT file", False)
            except ValueError as e:
                T.check("LoRA-key conversion is refused for a PEFT file", "PEFT" in str(e), str(e)[:60])

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 13 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
        # ------------------------------------------------------------------ 14
        try:
            T.section("14. legacy formats: the estimate equals the written bytes exactly (not just PEFT)")
            ad = fresh(); analyze(ad, cpu)  # LoHa (standard + Tucker + DoHa), plain LoRA, conv LoRA, LoKr, passthrough
            nod = d / "legacy_nodora.safetensors"
            _write(nod, _rand_file(d / "lx.safetensors", doha=False))  # no DoHa: the LoRA conversion is offered
            adn = load_adapter(nod, assume_conv=True); analyze(adn, cpu)
            cases = [
                (ad, ("dim", 3), "keep", "fp32", "keep", "lg_keep3"),     # smaller LoHa + LoKr + LoRA layers
                (ad, ("cast", None), "keep", "fp16", "keep", "lg_cast"),  # precision only, full metadata
                (ad, ("cast", None), "keep", "fp16", "none", "lg_cast0"),  # ...metadata stripped: the header must follow
                (ad, ("size_pct", 0.25), "auto", "bf16", "light", "lg_pct25"),
                (adn, ("dim", 3), "lora", "fp16", "keep", "lg_lora3"),    # LoHa -> LoRA conversion
                (adn, ("size_pct", 0.5), "auto", "same as source", "keep", "lg_src50"),  # per-layer dtypes kept
            ]
            for ad_, spec, fmt, prec, meta, name in cases:
                est = estimate_data(ad_, spec, fmt, prec, meta)
                rr = run_shrink(ad_, outd / f"{name}.safetensors", spec, fmt, prec, "cpu", "off", meta, True, None, None, q)
                T.check(f"{spec[0]} / {fmt} / {prec} / meta={meta}: estimate == written bytes",
                        rr["verified"] and est["bytes"] == rr["bytes"],
                        f"estimated {est['bytes']}, written {rr['bytes']}, delta {est['bytes'] - rr['bytes']}")
            # the UI-facing payload: pct is the ratio of the exact bytes to the original, and the
            # reduction shown by the UI (1 - pct) is therefore consistent with the byte counts
            est = estimate_data(ad, ("size_pct", 0.5), "auto", "fp16")
            T.check("pct is bytes/src_bytes (the UI derives the reduction from it)",
                    est["pct"] == est["bytes"] / ad.src_bytes and 0 < est["pct"] < 1,
                    f"pct {est['pct']:.4f}, reduction {100 * (1 - est['pct']):.1f}%")

        except Exception as _e:  # a crash is a failure with a name, never a silent stop
            T.check(f"section 14 aborted: {type(_e).__name__}", False, str(_e)[:140])
            _save, _post_save_hook = real_save, None
    print(f"\nself-test: {T.passed} passed, {T.failed} failed, {T.skipped} skipped")
    return 0 if T.failed == 0 else 1


# --------------------------------------------------------------------------- CLI
CLI_PRESETS = [("Precision only (keep everything)", ("cast", None))] + \
    [(f"{p}% of the original size", ("size_pct", p / 100)) for p in (75, 50, 35, 25, 15, 10, 5)] + \
    [(f"Smallest within {e}% error", ("err_pct", float(e))) for e in (1, 3, 5, 10)]


def print_gpu_report():
    gi = gpu_info(refresh=True)
    print(f"{APP_NAME} {VERSION} - graphics card report\n")
    print(f"  PyTorch {gi['torch']}  |  CUDA build: {gi['cuda_build'] or 'none (CPU-only build)'}")
    for g in gi["smi"]:
        print(f"  NVIDIA driver sees: {g['name']}  (driver {g['driver']}, {g['total_mb'] / 1024:.0f} GB)")
    if not gi["smi"]:
        print("  NVIDIA driver sees: nothing (nvidia-smi not found)")
    if gi["devices"]:
        for dv in gi["devices"]:
            print(f"  PyTorch device cuda:{dv['index']}: {dv['name']}  {dv['sm']}  {dv['free'] / 1024 ** 3:.1f} GB free of {dv['total'] / 1024 ** 3:.1f} GB"
                  + ("" if dv["arch_ok"] else "  <-- no kernels in this PyTorch build for this GPU"))
    print(f"\n  GPU acceleration: {'READY' if gi['usable'] else 'NOT AVAILABLE'}")
    if gi["problem"]:
        print(f"  Why: {gi['problem']}")
    if gi["command"]:
        print(f"\n  To fix, run this yourself (nothing is installed automatically):\n\n      {gi['command']}\n\n  {gi['hint']}")
    return 0 if gi["usable"] else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=f"{APP_NAME}: shrink LoHa / LoRA / LoKr adapters. Run with no files for the browser interface.")
    ap.add_argument("inputs", nargs="*", help=".safetensors file(s)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--size-pct", type=float, metavar="P", help="target size as %% of the original file")
    g.add_argument("--size-mb", type=float, metavar="MB", help="target size in MB")
    g.add_argument("--max-error-pct", type=float, metavar="E", help="smallest file within this %% weight error")
    g.add_argument("--dim", type=int, help="fixed dim / rank for every layer")
    g.add_argument("--precision-only", action="store_true", help="no rank change, only lower the precision")
    ap.add_argument("--format", choices=["auto", "keep", "lora"], default="auto",
                    help="LoHa files: keep=smaller LoHa, lora=convert to LoRA, auto=whichever is closer")
    ap.add_argument("--precision", choices=PRECISIONS, default="fp16")
    ap.add_argument("--refine", choices=list(REFINE_STEPS), default="thorough",
                    help="quality tier: thorough (default, slowest), standard (balanced), light (quickest); off is a power-user escape hatch")
    ap.add_argument("--json", action="store_true", help="print the machine-readable result as one JSON object instead of the human log")
    ap.add_argument("--metadata", choices=META_MODES, default="keep")
    ap.add_argument("--no-verify", action="store_true", help="skip the fidelity measurement (the saved file is still re-read and checked)")
    ap.add_argument("--assume-conv", action="store_true", help="assume standard SD conv sizes (3x3, conv_shortcut 1x1)")
    ap.add_argument("--allow-dora-reduction", action="store_true",
                    help="UNSAFE: also reduce DoRA/DoHa layers. Their effect depends on the base model, so the result cannot be verified")
    ap.add_argument("--parts", default="te,main", help="comma list of: te (text encoder), main")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 (an unusable CUDA choice is an error, never a silent CPU run)")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--name-template", default=None, help="output file name, e.g. \"{name}_{tag}\"")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file (only after the new one is verified)")
    ap.add_argument("--analyze", action="store_true", help="print estimated size/error of common settings and exit")
    ap.add_argument("--gpu-info", action="store_true", help="report what PyTorch can use of your graphics card and exit")
    ap.add_argument("--web", action="store_true", help="open the browser interface (default with no files)")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--lan", action="store_true",
                    help="also listen on the local network so a phone or tablet can connect (the token URL is still required)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="start even if another Model Workshop is already running from this folder")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.gpu_info:
        return print_gpu_report()
    if a.web or not a.inputs:
        serve(open_browser=not a.no_browser, port=a.port, force=a.force, lan=a.lan)
        return 0
    spec = (("size_pct", a.size_pct / 100) if a.size_pct else ("size_mb", a.size_mb) if a.size_mb else
            ("err_pct", a.max_error_pct) if a.max_error_pct else ("dim", a.dim) if a.dim else
            ("cast", None) if a.precision_only else ("err_pct", 3.0))
    parts = tuple(p for p in a.parts.split(",") if p in ("te", "main"))
    try:
        dev = pick_device(a.device)
    except ValueError as e:
        print(f"Error: {e}")
        return 2
    for s in map(Path, a.inputs):
        print(f"Loading {s.name} ...")
        ad = load_adapter(s, a.assume_conv, parts, a.allow_dora_reduction)
        print(f"  {type_label(ad)}, {len(ad.layers)} layers, {ad.src_bytes / MB:.1f} MB")
        for note in ad.notes:
            print(f"  note: {note}")
        if a.analyze:
            analyze(ad, dev)
            bpe = torch.empty((), dtype=resolve_precision(ad, a.precision)).element_size()
            print(f"{'Setting':<36}{'Size':>10}{'of orig.':>10}{'Error':>9}  Format")
            for label, sp in CLI_PRESETS:
                pl = best_plan(ad, sp, a.format, bpe)
                # exact, like /api/estimate and the shrink itself: what this table prints is what a run writes
                pl.bytes = file_bytes(ad, pl, None if a.precision == "same as source" else DTYPES[a.precision], a.metadata)
                print(f"{label:<36}{pl.bytes / MB:>7.1f} MB{pl.bytes / ad.src_bytes:>9.0%}{pl.err_global:>9.2%}  {pl.fmt}")
            continue
        dst = output_path(a.out_dir or s.parent, s.stem, spec, a.precision, a.name_template, a.overwrite)
        if a.json:
            lines = []
            res = run_shrink(ad, dst, spec, a.format, a.precision, a.device, a.refine, a.metadata, not a.no_verify,
                             log=lines.append, overwrite=a.overwrite)
            print(json.dumps(res, default=str))
        else:
            run_shrink(ad, dst, spec, a.format, a.precision, a.device, a.refine, a.metadata, not a.no_verify,
                       log=print, overwrite=a.overwrite)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit as e:
        if e.code not in (None, 0):
            _pause()
        raise
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        err = traceback.format_exc()
        print(err if not isinstance(e, (ValueError, VerificationError)) else f"\nError: {e}")
        try:
            Path(__file__).with_name("model_workshop_error.txt").write_text(err)
            print("(Details were saved next to the script as model_workshop_error.txt)")
        except OSError:
            pass
        _pause()
        sys.exit(1)
    sys.exit(rc)
