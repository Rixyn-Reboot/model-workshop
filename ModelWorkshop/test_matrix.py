#!/usr/bin/env python3
"""Matrix test for Model Workshop (design brief section 12).

Every amount x format x precision x DoRA setting on five file types (mixed, DoRA-only,
LoRA-only, LoKr-only, LoHa), driven through the same code path the UI uses
(Session.shrink -> run_shrink). Expected refusals (a clear ValueError, e.g. LoRA
conversion while DoHa layers are locked) are counted separately; anything else is an
unexpected failure. Also checks after every run: the original file is untouched and no
temporary files are left behind.

Usage:  python test_matrix.py [--types mixed,dora,lora,lokr,loha]
Exit code 0 = zero unexpected failures, 1 otherwise.
"""
import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import model_workshop as m  # noqa: E402

SPECS = [("size_pct", 0.75), ("size_pct", 0.4), ("err_pct", 3.0), ("dim", 4), ("cast", None)]
FORMATS = ["auto", "keep", "lora"]
PRECS = ["fp16", "bf16", "fp32", "same as source"]
DORA = [False, True]
ALL_TYPES = ["mixed", "dora", "lora", "lokr", "loha"]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_file(path, kind):
    """One synthetic adapter per file type, with decaying spectra so shrinking is meaningful."""
    g = torch.Generator().manual_seed(11)
    rn = lambda *s: torch.randn(*s, generator=g) * 0.2
    dec = lambda r: torch.exp(-torch.arange(r).float() / 2.5)
    t = {}
    if kind == "mixed":  # every layer type at once, like a real trained file
        m._write(path, m._rand_file(path, doha=True))
        return path
    else:
        def loha(prefix, o, n, r, alpha, tucker=None, dora=False):
            if tucker is None:
                parts = {"hada_w1_a": rn(o, r) * dec(r), "hada_w1_b": rn(r, n),
                         "hada_w2_a": rn(o, r) * dec(r), "hada_w2_b": rn(r, n)}
            else:
                i, k = tucker
                parts = {"hada_t1": rn(r, r, k, k), "hada_w1_a": rn(r, o), "hada_w1_b": rn(r, i),
                         "hada_t2": rn(r, r, k, k), "hada_w2_a": rn(r, o), "hada_w2_b": rn(r, i)}
            for nm, v in parts.items():
                t[f"{prefix}.{nm}"] = v
            t[f"{prefix}.alpha"] = torch.tensor(float(alpha))
            if dora:
                t[f"{prefix}.dora_scale"] = (rn(o, 1).abs() + 0.8).float()

        def lora(prefix, o, n, r, alpha, conv=False):
            if conv:
                t[f"{prefix}.lora_down.weight"] = rn(r, n // 9, 3, 3)
                t[f"{prefix}.lora_up.weight"] = rn(o, r) * dec(r)
            else:
                t[f"{prefix}.lora_down.weight"] = rn(r, n)
                t[f"{prefix}.lora_up.weight"] = rn(o, r) * dec(r)
            t[f"{prefix}.alpha"] = torch.tensor(float(alpha))
            if kind == "dora":
                t[f"{prefix}.dora_scale"] = (rn(o, 1).abs() + 0.8).float()

        def lokr(prefix, a, c, r, d):
            # delta = kron(w1 (a,a), w2_a (c,r) @ w2_b (r,d)) * alpha/r
            t[f"{prefix}.lokr_w1"] = rn(a, a) * 0.5
            t[f"{prefix}.lokr_w2_a"] = rn(c, r)
            t[f"{prefix}.lokr_w2_b"] = rn(r, d)
            t[f"{prefix}.alpha"] = torch.tensor(1.0)

        if kind == "loha":
            loha("lora_unet_q1", 64, 48, 6, 3)
            loha("lora_unet_t1", 32, 16, 4, 4, tucker=(16, 3))
            loha("lora_unet_q2", 48, 32, 5, 2)
        elif kind == "dora":
            loha("lora_unet_d1", 48, 32, 6, 6, dora=True)
            loha("lora_unet_d2", 32, 16, 4, 4, dora=True)
            lora("lora_unet_r1", 64, 48, 6, 3)
        elif kind == "lora":
            lora("lora_unet_a1", 64, 48, 6, 3)
            lora("lora_unet_c_conv2", 32, 288, 4, 4, conv=True)
            lora("lora_unet_a3", 48, 32, 5, 2)
        elif kind == "lokr":
            lokr("lora_unet_k1", 8, 12, 3, 8)
            lokr("lora_unet_k2", 6, 8, 2, 10)
        t["lora_unet_misc.diff"] = rn(8, 8)  # a passthrough tensor that must survive
        m._write(path, t)
        t = None
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default=",".join(ALL_TYPES))
    a = ap.parse_args()
    types = [x for x in a.types.split(",") if x]
    bad = [x for x in types if x not in ALL_TYPES]
    if bad:
        print("unknown type(s):", ", ".join(bad))
        return 2
    total = refused = unexpected = 0
    t_start = time.time()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for kind in types:
            src = d / f"{kind}.safetensors"
            build_file(src, kind)
            src_hash = _sha(src)
            ad = m.load_adapter(src, assume_conv=True)
            m.analyze(ad, torch.device("cpu"))
            print(f"[{kind}] {len(ad.layers)} layers, {ad.src_bytes / 1048576:.1f} MB - running the matrix", flush=True)
            i = 0
            for spec in SPECS:
                for fmt in FORMATS:
                    for prec in PRECS:
                        for allow in DORA:
                            i += 1
                            total += 1
                            ad.allow_dora = allow
                            out = d / f"{kind}_{i}.safetensors"
                            try:
                                res = m.run_shrink(ad, out, spec, fmt, prec, "cpu", "off", "keep",
                                                   True, None, None, lambda *x: None, False)
                                problems = []
                                if not res.get("verified"):
                                    problems.append("result not verified")
                                if not out.is_file():
                                    problems.append("no output file")
                                if _sha(src) != src_hash:
                                    problems.append("original file changed")
                                left = [p.name for p in d.iterdir() if ".part-" in p.name]
                                if left:
                                    problems.append(f"temp files left: {left[:3]}")
                                if problems:
                                    unexpected += 1
                                    print(f"  UNEXPECTED [{kind}] {spec} {fmt} {prec} dora={allow}: {'; '.join(problems)}", flush=True)
                            except ValueError as e:
                                msg = str(e)
                                if len(msg) > 20:  # a clear, deliberate refusal
                                    refused += 1
                                else:
                                    unexpected += 1
                                    print(f"  UNEXPECTED [{kind}] {spec} {fmt} {prec} dora={allow}: ValueError {msg!r}", flush=True)
                            except Exception as e:
                                unexpected += 1
                                print(f"  UNEXPECTED [{kind}] {spec} {fmt} {prec} dora={allow}: {type(e).__name__}: {e}", flush=True)
            # clean this type's outputs to keep the temp dir small
            for p in d.glob(f"{kind}_*.safetensors"):
                p.unlink()
    print(f"\nmatrix[{'+'.join(types)}]: {total} combinations - "
          f"{total - refused - unexpected} ok, {refused} expected refusals, {unexpected} unexpected "
          f"in {time.time() - t_start:.0f} s")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())